#include "batch_arith.h"
#include "batch_mul_ntt.h"
#include "batch_mul_addsub_asm.h"
#include "batch_mul_addsub_warp.h"
#include <cuda/warp>
#include <cstdlib>

const uint32_t arr_root0 = 0x46038aeb;
const uint32_t arr_root1 = 0x55c21a87;
const uint32_t arr_root2 = 0xa257c693;

const uint32_t arr_root65536_0 = 0xea78dff7;
const uint32_t arr_root65536_1 = 0xbcc6f614;
const uint32_t arr_root65536_2 = 0x2c17ad1;

const uint32_t arr_inv2_0 = 0x80000001;
const uint32_t arr_inv2_1 = 0xffffffff;
const uint32_t arr_inv2_2 = 0x7fffffff;

#include "ntt_mod96.cuh"
#include "ntt_crt.cuh"
#include <type_traits>

__device__ uint32_t bitrev16(uint32_t idx){
    return __brev(idx) >> 16;
}

__global__ void fill_in_power_table(uint3 * table, int n, uint3 root){
    if (threadIdx.x == 0){
        table[0] = make_uint3(1, 0, 0);
    }
    __syncthreads();
    for (int l = 1; l < n; l += l){
        for (int i = l + threadIdx.x; i < l + l; i += blockDim.x){
            table[i] = mul_mod(table[i - l], root);
        }
        root = mul_mod(root, root);
        __syncthreads();
    }
}

__global__ void fill_in_power_table_linear(uint3 * table, int n, uint3 root){
    if (threadIdx.x == 0){
        uint3 value = make_uint3(1, 0, 0);
        for (int i = 0; i < n; ++i){
            table[i] = value;
            value = mul_mod(value, root);
        }
    }
}

__global__ void fill_in_power_table_bitrev16(uint3 * table, int n, uint3 root){
    if (threadIdx.x == 0){
        table[0] = make_uint3(1, 0, 0);
    }
    __syncthreads();
    for (int l = 1; l < n; l += l){
        for (int i = l + threadIdx.x; i < l + l; i += blockDim.x){
            table[bitrev16(i)] = mul_mod(table[bitrev16(i - l)], root);
        }
        root = mul_mod(root, root);
        __syncthreads();
    }
}

struct Wide {
    static __device__ __forceinline__ uint3 add(uint3 x, uint3 y) { return add_mod(x,y); }
    static __device__ __forceinline__ uint3 sub(uint3 x, uint3 y) { return sub_mod(x,y); }
    static __device__ __forceinline__ uint3 mul(uint3 x, uint3 y) { return mul_mod(x,y); }
    static __device__ __forceinline__ uint3 input(unsigned x) { return make_uint3(x,0,0); }
    static __device__ __forceinline__ uint3 one() { return input(1); }
    static __device__ __forceinline__ uint3 output(uint3 x) { return x; }
};

static bool use_crt(NTTPrecomputedTables t, size_t length) {
    return t.crt && length <= (1u << 26) && !std::getenv("GPUPI_NO_CRT");
}

template<class F>
__global__ void expand_roots(uint3 *expanded, const uint3 *lo, const uint3 *hi) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    expanded[i] = F::mul(lo[i & 65535], hi[i >> 16]);
}

template<class F>
__device__ __forceinline__ uint3 lookup_root(uint32_t idx, const uint3 *hi,
    const uint3 *lo, uint32_t mask) {
    const uint3 w = lo[idx & mask];
    return idx <= mask ? w : F::mul(w, hi[(idx & ~mask) >> 16]);
}

template<class F>
__global__ void fft_level_forward(uint3 * parts, int k, int i, const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2, size_t N){
    uint32_t step = 1 << (k - 1 - i);
    uint32_t seq_len = 1 << i;
    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 1)); j += blockDim.x * gridDim.x){
        size_t offset = (j >> (k - 1 - i)) << (k - i);
        uint32_t seq_id = (j >> (k - 1 - i)) & (seq_len - 1);
        uint32_t step_id = j & (step - 1);
        //uint32_t bitrev_seq_id = __brev((uint32_t)seq_id * 2);
        uint32_t bitrev_seq_id = (uint32_t)seq_id * 2;
        uint3 twiddle_factor = F::mul(
            roots_table_lv1[bitrev_seq_id >> 16],
            roots_table_lv2[bitrev_seq_id & 0xffff]
        );
        uint3 u = parts[offset +        step_id];
        uint3 v = parts[offset + step + step_id];
        uint3 w = F::mul(v, twiddle_factor);
        v = F::sub(u, w);
        u = F::add(u, w);
        parts[offset +        step_id] = u;
        parts[offset + step + step_id] = v;
    }
}

template<class F>
__global__ void fft_level_forward_radix16(
    uint3 *parts, int k, int i,
    const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2,
    size_t N
){
    const uint32_t step = 1u << (k - 4 - i);
    const uint32_t seq_len = 1u << i;

    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 4)); j += blockDim.x * gridDim.x){
        size_t group = j >> (k - 4 - i);
        size_t offset = group << (k - i);
        uint32_t seq_id = (uint32_t)(group & (seq_len - 1));
        uint32_t step_id = (uint32_t)(j & (step - 1));

        uint32_t bitrev_seq_id0 = (uint32_t)seq_id * 2;
        uint32_t bitrev_seq_id10 = (uint32_t)(seq_id * 2 + 0) * 2;
        uint32_t bitrev_seq_id11 = (uint32_t)(seq_id * 2 + 1) * 2;
        uint32_t bitrev_seq_id20 = (uint32_t)(seq_id * 4 + 0) * 2;
        uint32_t bitrev_seq_id21 = (uint32_t)(seq_id * 4 + 1) * 2;
        uint32_t bitrev_seq_id22 = (uint32_t)(seq_id * 4 + 2) * 2;
        uint32_t bitrev_seq_id23 = (uint32_t)(seq_id * 4 + 3) * 2;

        uint3 w0 = F::mul(roots_table_lv1[bitrev_seq_id0 >> 16], roots_table_lv2[bitrev_seq_id0 & 0xffff]);
        uint3 w10 = F::mul(roots_table_lv1[bitrev_seq_id10 >> 16], roots_table_lv2[bitrev_seq_id10 & 0xffff]);
        uint3 w11 = F::mul(roots_table_lv1[bitrev_seq_id11 >> 16], roots_table_lv2[bitrev_seq_id11 & 0xffff]);
        uint3 w20 = F::mul(roots_table_lv1[bitrev_seq_id20 >> 16], roots_table_lv2[bitrev_seq_id20 & 0xffff]);
        uint3 w21 = F::mul(roots_table_lv1[bitrev_seq_id21 >> 16], roots_table_lv2[bitrev_seq_id21 & 0xffff]);
        uint3 w22 = F::mul(roots_table_lv1[bitrev_seq_id22 >> 16], roots_table_lv2[bitrev_seq_id22 & 0xffff]);
        uint3 w23 = F::mul(roots_table_lv1[bitrev_seq_id23 >> 16], roots_table_lv2[bitrev_seq_id23 & 0xffff]);

        uint3 w3[8];
        #pragma unroll
        for (int g = 0; g < 8; g++){
            uint32_t bitrev_seq_id3 = (uint32_t)(seq_id * 8 + g) * 2;
            w3[g] = F::mul(roots_table_lv1[bitrev_seq_id3 >> 16], roots_table_lv2[bitrev_seq_id3 & 0xffff]);
        }

        size_t base = offset + step_id;

        uint3 x[16];
        #pragma unroll
        for (int t = 0; t < 16; t++){
            x[t] = parts[base + (size_t)step * t];
        }

        // stage i
        uint3 a[16];
        #pragma unroll
        for (int t = 0; t < 8; t++){
            uint3 wx = F::mul(x[t + 8], w0);
            a[t] = F::add(x[t], wx);
            a[t + 8] = F::sub(x[t], wx);
        }

        // stage i+1
        uint3 b[16];
        #pragma unroll
        for (int g = 0; g < 2; g++){
            uint3 w = (g == 0) ? w10 : w11;
            #pragma unroll
            for (int t = 0; t < 4; t++){
                int idx = g * 8 + t;
                uint3 wa = F::mul(a[idx + 4], w);
                b[idx] = F::add(a[idx], wa);
                b[idx + 4] = F::sub(a[idx], wa);
            }
        }

        // stage i+2
        uint3 c[16];
        #pragma unroll
        for (int g = 0; g < 4; g++){
            uint3 w = (g == 0) ? w20 : (g == 1 ? w21 : (g == 2 ? w22 : w23));
            #pragma unroll
            for (int t = 0; t < 2; t++){
                int idx = g * 4 + t;
                uint3 wb = F::mul(b[idx + 2], w);
                c[idx] = F::add(b[idx], wb);
                c[idx + 2] = F::sub(b[idx], wb);
            }
        }

        // stage i+3
        #pragma unroll
        for (int g = 0; g < 8; g++){
            int idx = g * 2;
            uint3 wc = F::mul(c[idx + 1], w3[g]);
            parts[base + (size_t)step * idx] = F::add(c[idx], wc);
            parts[base + (size_t)step * (idx + 1)] = F::sub(c[idx], wc);
        }
    }
}

template<class F>
__global__ void fft_level_forward_radix16_initial(
    uint32_t * A, uint32_t * B, uint3 * parts, int k, int i,
    const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2,
    size_t N, uint32_t L_a, uint32_t L_b, uint32_t stride_A, uint32_t stride_B,
    bool square = false
){
    const uint32_t step = 1u << (k - 4 - i);
    size_t N_half = square ? N : N >> 1;

    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 4)); j += blockDim.x * gridDim.x){
        size_t group = j >> (k - 4 - i);
        size_t offset = group << (k - i);
        uint32_t step_id = (uint32_t)(j & (step - 1));

        uint3 w0 = F::one();
        uint3 w10 = w0;
        uint3 w11 = roots_table_lv2[2];
        uint3 w20 = w0;
        uint3 w21 = w11;
        uint3 w22 = roots_table_lv2[4];
        uint3 w23 = roots_table_lv2[6];

        uint3 w3[8];
        w3[0] = w0;
        w3[1] = w11;
        w3[2] = w22;
        w3[3] = w23;
        w3[4] = roots_table_lv2[8];
        w3[5] = roots_table_lv2[10];
        w3[6] = roots_table_lv2[12];
        w3[7] = roots_table_lv2[14];

        size_t base = offset + step_id;

        uint3 x[16];
        #pragma unroll
        for (int t = 0; t < 16; t++){
            if (group < N_half){
                size_t offset_input = group * stride_A;
                uint32_t idx = step_id + (size_t)step * t;
                x[t] = F::input(idx < L_a ? A[offset_input + idx] : 0);
            }else{
                size_t offset_input = (group - N_half) * stride_B;
                uint32_t idx = step_id + (size_t)step * t;
                x[t] = F::input(idx < L_b ? B[offset_input + idx] : 0);
            }
        }

        // stage i
        uint3 a[16];
        #pragma unroll
        for (int t = 0; t < 8; t++){
            uint3 wx = F::mul(x[t + 8], w0);
            a[t] = F::add(x[t], wx);
            a[t + 8] = F::sub(x[t], wx);
        }

        // stage i+1
        uint3 b[16];
        #pragma unroll
        for (int g = 0; g < 2; g++){
            uint3 w = (g == 0) ? w10 : w11;
            #pragma unroll
            for (int t = 0; t < 4; t++){
                int idx = g * 8 + t;
                uint3 wa = F::mul(a[idx + 4], w);
                b[idx] = F::add(a[idx], wa);
                b[idx + 4] = F::sub(a[idx], wa);
            }
        }

        // stage i+2
        uint3 c[16];
        #pragma unroll
        for (int g = 0; g < 4; g++){
            uint3 w = (g == 0) ? w20 : (g == 1 ? w21 : (g == 2 ? w22 : w23));
            #pragma unroll
            for (int t = 0; t < 2; t++){
                int idx = g * 4 + t;
                uint3 wb = F::mul(b[idx + 2], w);
                c[idx] = F::add(b[idx], wb);
                c[idx + 2] = F::sub(b[idx], wb);
            }
        }

        // stage i+3
        #pragma unroll
        for (int g = 0; g < 8; g++){
            int idx = g * 2;
            uint3 wc = F::mul(c[idx + 1], w3[g]);
            parts[base + (size_t)step * idx] = F::add(c[idx], wc);
            parts[base + (size_t)step * (idx + 1)] = F::sub(c[idx], wc);
        }
    }
}

template<class F>
__global__ void fft_level_forward_radix32(
    uint3 *parts, int k, int i,
    const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2,
    size_t N
){
    __shared__ uint3 local_coefs[32][32];
    const uint32_t step = 1u << (k - 5 - i);
    const uint32_t seq_len = 1u << i;
    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 5)); j += blockDim.x * gridDim.x){
        size_t group = j >> (k - 5 - i);
        size_t offset = group << (k - i);
        uint32_t seq_id = (uint32_t)(group & (seq_len - 1));
        uint32_t step_id = (uint32_t)(j & (step - 1));
        for (int t = threadIdx.y; t < 32; t += blockDim.y){
            local_coefs[t][threadIdx.x] = parts[offset + step_id + (size_t)step * t];
        }
        __syncthreads();
        for (int lv = 4; lv >= 0; lv--){
            uint32_t stride = 1u << lv;
            for (int t = threadIdx.y; t < 16; t += blockDim.y){
                int idx = ((t >> lv) << lv) + t;
                uint32_t bitrev_seq_id = ((seq_id << (4 - lv)) | (idx >> (lv + 1))) * 2;
                uint3 twiddle_factor = roots_table_lv2[bitrev_seq_id & 0xffff];
                if (bitrev_seq_id >= 65536){
                    twiddle_factor = F::mul(twiddle_factor, roots_table_lv1[bitrev_seq_id >> 16]);
                }
                /*uint3 twiddle_factor = F::mul(
                    roots_table_lv1[bitrev_seq_id >> 16],
                    roots_table_lv2[bitrev_seq_id & 0xffff]
                );*/
                uint3 u = local_coefs[idx][threadIdx.x];
                uint3 v = local_coefs[idx + stride][threadIdx.x];
                uint3 w = F::mul(v, twiddle_factor);
                local_coefs[idx][threadIdx.x] = F::add(u, w);
                local_coefs[idx + stride][threadIdx.x] = F::sub(u, w);
            }
            __syncthreads();
        }
        for (int t = threadIdx.y; t < 32; t += blockDim.y){
             parts[offset + step_id + (size_t)step * t] = local_coefs[t][threadIdx.x];
        }
        __syncthreads();
    }
}

template<class F>
__global__ void fft_level_forward_radix32_initial(
    uint32_t * A, uint32_t * B, uint3 *parts, int k, int i,
    const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2,
    size_t N, uint32_t L_a, uint32_t L_b, uint32_t stride_A, uint32_t stride_B,
    bool square = false
){
    __shared__ uint3 local_coefs[32][32];
    const uint32_t step = 1u << (k - 5);

    size_t N_half = square ? N : N >> 1;
    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 5)); j += blockDim.x * gridDim.x){
        size_t group = j >> (k - 5);
        size_t offset = group << k;

        uint32_t step_id = (uint32_t)(j & (step - 1));
        for (int t = threadIdx.y; t < 32; t += blockDim.y){
            if (group < N_half){
                size_t offset_input = group * stride_A;
                uint32_t idx = step_id + (size_t)step * t;
                local_coefs[t][threadIdx.x] = F::input(idx < L_a ? A[offset_input + idx] : 0);
            }else{
                size_t offset_input = (group - N_half) * stride_B;
                uint32_t idx = step_id + (size_t)step * t;
                local_coefs[t][threadIdx.x] = F::input(idx < L_b ? B[offset_input + idx] : 0);
            }
        }
        __syncthreads();
        for (int lv = 4; lv >= 0; lv--){
            uint32_t stride = 1u << lv;
            for (int t = threadIdx.y; t < 16; t += blockDim.y){
                int idx = ((t >> lv) << lv) + t;
                uint32_t bitrev_seq_id = (idx >> (lv + 1)) * 2;
                const uint3 twiddle_factor = roots_table_lv2[bitrev_seq_id];
                uint3 u = local_coefs[idx][threadIdx.x];
                uint3 v = local_coefs[idx + stride][threadIdx.x];
                uint3 w = bitrev_seq_id ? F::mul(v, twiddle_factor) : v;
                local_coefs[idx][threadIdx.x] = F::add(u, w);
                local_coefs[idx + stride][threadIdx.x] = F::sub(u, w);
            }
            __syncthreads();
        }
        for (int t = threadIdx.y; t < 32; t += blockDim.y){
             parts[offset + step_id + (size_t)step * t] = local_coefs[t][threadIdx.x];
        }
        __syncthreads();
    }
}

// Limb inputs in a zero-padded upper half remain 32-bit after the first
// butterfly. Fold the fourth product limb using 2^96 = 2^32 - 1 mod p.
__device__ __forceinline__ uint3 mul_limb_mod(uint3 w, uint32_t limb) {
    const uint64_t x = (uint64_t)w.x * limb;
    const uint64_t y = (uint64_t)w.y * limb + (x >> 32);
    const uint64_t z = (uint64_t)w.z * limb + (y >> 32);
    const uint32_t h = z >> 32;
    const uint32_t lo = sub_cc(0, h);
    const uint32_t mid = subc(h, 0);
    const uint32_t a = add_cc((uint32_t)x, lo);
    const uint32_t b = addc_cc((uint32_t)y, mid);
    const uint32_t c = addc_cc((uint32_t)z, 0);
    const uint32_t fix = addc(0, 0) | ((b & c) == 0xffffffffu && a != 0);
    const uint32_t r0 = add_cc(a, 0u - fix);
    const uint32_t r1 = addc_cc(b, 0);
    const uint32_t r2 = addc(c, 0);
    return make_uint3(r0, r1, r2);
}

__device__ __forceinline__ int radix256_index(int level, int lane, int reg) {
    if (level >= 5) return lane + 32 * reg;
    if (level >= 3) return (lane / 4) * 32 + (lane % 4) + 4 * reg;
    return 8 * lane + reg;
}

__host__ __device__ static size_t carry_stride(int k, size_t L) {
    size_t K = (size_t)1 << k;
    return ((L > K ? L : K) + 31) / 32 * 2;
}

// Normalize 32 adjacent convolution coefficients. Adding the preceding
// lane's local carry (0..2) leaves a one-bit carry chain; a single integer
// addition propagates all its generate bits through the ballot mask.
__device__ __forceinline__ uint32_t normalize_warp_limb(uint32_t x,
    uint32_t y, uint32_t z, uint32_t lane, uint32_t &carry_out) {
    const uint64_t sum = (uint64_t)x + y + z;
    const uint32_t local = sum >> 32;
    const uint32_t previous = __shfl_up_sync(0xffffffffu, local, 1);
    const uint32_t limb = (uint32_t)sum + (lane ? previous : 0);
    const uint32_t generate = __ballot_sync(0xffffffffu, limb < (uint32_t)sum);
    const uint32_t propagate = __ballot_sync(0xffffffffu, limb == 0xffffffffu);
    const uint32_t incoming = ((generate << 1) + propagate) ^ propagate;
    const uint32_t bit = (incoming >> lane) & 1u;
    carry_out = local + (((generate | (propagate & incoming)) >> lane) & 1u);
    return limb + bit;
}

// Each thread owns eight coefficients. Three stages at either end of the
// tile operate on registers. The two shared-memory transposes change which
// three index bits are local without scattering device-memory accesses.
template<class F, bool inverse, bool initial = false, bool reverse_limbs = false, bool low_output = false, bool finish = false>
__global__ __launch_bounds__(finish ? 1024 : 512, finish ? 1 : 2) void fft_radix256(uint3 *parts, int k, int i,
    const uint3 *__restrict__ high, const uint3 *__restrict__ low, size_t rows,
    const uint32_t *A = nullptr, const uint32_t *B = nullptr,
    uint32_t La = 0, uint32_t Lb = 0, uint32_t sa = 0, uint32_t sb = 0,
    bool single = false, uint32_t *ret = nullptr, uint32_t *carry_buf = nullptr,
    const uint3 *tail = nullptr, int tail_k = 0, uint32_t wrap = 0) {
    constexpr int width = finish ? 32 : 16;
    extern __shared__ uint3 tile_data[];
    auto tile = reinterpret_cast<uint3 (*)[width]>(tile_data);
    const int start = initial ? 0 : (inverse ? i - 7 : i);
    const int log_step = k - 8 - start;
    const uint32_t step = 1u << log_step;
    const int y = threadIdx.y;
    for (size_t j = (size_t)blockIdx.x * width + threadIdx.x;
         j < (rows << (k - 8)); j += gridDim.x * width) {
        const size_t group = j >> log_step;
        const uint32_t seq = group & ((1u << start) - 1);
        const uint32_t column = j & (step - 1);
        const size_t base = (group << (k - start)) + column;
        const bool half_input = initial && (single || group < rows / 2 ? La : Lb) <= (1u << (k - 1));
        uint3 x[8];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int t = radix256_index(inverse ? 0 : 7, y, n);
            if constexpr (initial) {
                const bool first = single || group < rows / 2;
                const uint32_t idx = column + t * step;
                const uint32_t *row = first ? A + group * sa : B + (group - rows / 2) * sb;
                const uint32_t length = first ? La : Lb;
                const uint32_t limb = idx < length ? row[reverse_limbs ? -(int64_t)idx : (int64_t)idx] : 0;
                x[n] = F::input(limb);
            } else x[n] = parts[base + (size_t)step * t];
        }
        #pragma unroll
        for (int stage = 0; stage < 8; ++stage) {
            const int lv = inverse ? stage : 7 - stage;
            const bool upper = lv >= 5;
            if (stage == 3 || stage == 5) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int from = radix256_index(inverse ? lv - 1 : lv + 1, y, n);
                    tile[from][threadIdx.x] = x[n];
                }
                __syncthreads();
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int to = radix256_index(lv, y, n);
                    x[n] = tile[to][threadIdx.x];
                }
                __syncthreads();
            }
            const int bit = upper ? lv - 5 : (lv >= 3 ? lv - 2 : lv);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int a = t + ((t >> bit) << bit), b = a + (1 << bit);
                const int index = radix256_index(lv, y, a);
                uint32_t r = ((seq << (7 - lv)) + (index >> (lv + 1))) * 2;
                if constexpr (inverse) r = __brev(-__brev(r));
                uint3 w = low[r & 65535];
                if (!initial && !finish && r >= 65536) w = F::mul(w, high[r >> 16]);
                if constexpr (inverse) {
                    if constexpr (low_output) {
                        if (lv == 7) {
                            x[a] = F::add(x[a], x[b]);
                            continue;
                        }
                    }
                    const uint3 diff = F::sub(x[a], x[b]);
                    x[a] = F::add(x[a], x[b]);
                    x[b] = finish && r == 0 ? diff : F::mul(diff, w);
                } else {
                    if (stage == 0 && half_input) {
                        x[b] = x[a];
                        continue;
                    }
                    const uint3 v = initial && r == 0 ? x[b] :
                        (std::is_same_v<F, Wide> && stage == 1 && half_input ? mul_limb_mod(w, x[b].x) : F::mul(x[b], w));
                    x[b] = F::sub(x[a], v);
                    x[a] = F::add(x[a], v);
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int t = radix256_index(inverse ? 7 : 0, y, n);
            if constexpr (finish) {
                const uint32_t idx = column + step * t;
                uint3 v = x[n];
                if (idx + 1 < wrap)
                    v = F::sub(v, tail[(group << tail_k) + wrap - 2 - idx]);
                v = F::output(v);
                const unsigned lane = threadIdx.x;
                const uint32_t py = __shfl_up_sync(0xffffffffu, v.y, 1);
                const uint32_t pz = __shfl_up_sync(0xffffffffu, v.z, 1);
                const uint32_t ppz = __shfl_up_sync(0xffffffffu, v.z, 2);
                uint32_t carry;
                uint32_t word = normalize_warp_limb(v.x, lane ? py : 0,
                    lane > 1 ? ppz : 0, lane, carry);
                if (idx < La) ret[group * sa + idx] = word;
                if (lane == 31) {
                    uint64_t c = ((uint64_t)v.z << 32) + v.y + pz + carry;
                    size_t pos = group * carry_stride(k, La) + (idx >> 5) * 2;
                    carry_buf[pos] = (unsigned)c;
                    carry_buf[pos + 1] = c >> 32;
                }
            } else if (!low_output || column + step * t < La)
                parts[base + (size_t)step * t] = x[n];
        }
    }
}

void init_ntt_precomputed_tables(NTTPrecomputedTables * tables){
    fill_in_power_table_bitrev16<<<1, 1024>>>(tables->roots_table_lv1, 65536, make_uint3(arr_root0, arr_root1, arr_root2));
    fill_in_power_table_bitrev16<<<1, 1024>>>(tables->roots_table_lv2, 65536, make_uint3(arr_root65536_0, arr_root65536_1, arr_root65536_2));
    fill_in_power_table_linear<<<1, 1>>>(tables->inv2n_table, 33, make_uint3(arr_inv2_0, arr_inv2_1, arr_inv2_2));
    if (tables->crt) {
        auto t = tables->crt_tables();
        init_crt_roots<<<256,256>>>(t.roots_table_lv1,t.roots_table_lv2,t.inv2n_table);
        expand_roots<CRT><<<(1u << kRootTableBits) / 256, 256>>>(
            t.expanded, t.roots_table_lv2, t.roots_table_lv1);
    }
    if (tables->expanded)
        expand_roots<Wide><<<(1u << kRootTableBits) / 256, 256>>>(
            tables->expanded, tables->roots_table_lv2, tables->roots_table_lv1);
    int device, limit;
    tables->finish256 = cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess &&
        limit >= 98304 && !std::getenv("GPUPI_NO_FINISH256");
    // The final tile spans a full warp of adjacent columns to emit carry
    // summaries directly. Use the ordinary schedule on smaller devices.
    if (tables->finish256) {
        tables->finish256 = cudaFuncSetAttribute(fft_radix256<Wide, true, false, false, false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) == cudaSuccess &&
            cudaFuncSetAttribute(fft_radix256<CRT, true, false, false, false, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) == cudaSuccess;
        if (!tables->finish256) cudaGetLastError();
    }
}

// Two adjacent butterfly levels share four coefficients and three roots.
// Keep the intermediate values in registers across the two levels.
template<class F, bool inverse>
__device__ __forceinline__ void local_radix4(uint3 *a, uint32_t size,
    uint32_t seq, int lv, const uint3 *hi, const uint3 *lo, uint32_t mask) {
    const uint32_t stride = 1u << lv;
    for (uint32_t t = threadIdx.x; t < size / 4; t += blockDim.x) {
        const uint32_t group = t >> lv;
        const uint32_t idx = t + 3 * (group << lv);
        const uint32_t root = ((seq * size) >> (lv + 2)) + group;
        uint3 x[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) x[n] = a[idx + n * stride];
        #pragma unroll
        for (int stage = 0; stage < 2; ++stage) {
            const int bit = inverse ? stage : 1 - stage;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int p = n << (1 - bit), q = p + (1 << bit);
                uint32_t r = bit ? 2 * root : 4 * root + 2 * n;
                if constexpr (inverse) r = __brev(-__brev(r));
                const uint3 w = lookup_root<F>(r, hi, lo, mask);
                if constexpr (inverse) {
                    const uint3 diff = F::sub(x[p], x[q]);
                    x[p] = F::add(x[p], x[q]);
                    x[q] = F::mul(diff, w);
                } else {
                    const uint3 v = F::mul(x[q], w);
                    x[q] = F::sub(x[p], v);
                    x[p] = F::add(x[p], v);
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) a[idx + n * stride] = x[n];
    }
}

// Process levels [first, end) of one shared-memory tile. Both directions
// leave at most one unpaired radix-2 level.
template<class F, bool inverse>
__device__ __forceinline__ void local_levels(uint3 *a, uint32_t size,
    uint32_t seq, int first, int end, const uint3 *hi, const uint3 *lo, uint32_t mask) {
    while (end - first >= 2) {
        local_radix4<F, inverse>(a, size, seq, inverse ? first : end - 2, hi, lo, mask);
        __syncthreads();
        if constexpr (inverse) first += 2;
        else end -= 2;
    }
    if (first >= end) return;
    const uint32_t stride = 1u << first;
    for (uint32_t t = threadIdx.x; t < size / 2; t += blockDim.x) {
        const uint32_t group = t >> first;
        const uint32_t idx = t + (group << first);
        uint32_t r = (((seq * size) >> (first + 1)) + group) * 2;
        if constexpr (inverse) r = __brev(-__brev(r));
        const uint3 w = lookup_root<F>(r, hi, lo, mask);
        const uint3 u = a[idx], v = a[idx + stride];
        if constexpr (inverse) {
            a[idx] = F::add(u, v);
            a[idx + stride] = F::mul(F::sub(u, v), w);
        } else {
            const uint3 z = F::mul(v, w);
            a[idx] = F::add(u, z);
            a[idx + stride] = F::sub(u, z);
        }
    }
    __syncthreads();
}

template<class F, int max_local_size>
__global__ void fft_level_forward_final(
    uint3 * parts, int k, int i,
    const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2,
    size_t N, uint32_t mask = 65535
){
    uint32_t local_size = 1u << (k - i);
    uint32_t seq_len = 1u << i;
    __shared__ uint3 local_coefs[max_local_size];
    for (size_t j = ((size_t)blockIdx.x) << (k - i); j < (N << k); j += gridDim.x << (k - i)){
        uint32_t seq_id = (j >> (k - i)) & (seq_len - 1);
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            local_coefs[t] = parts[j + t];
        }
        __syncthreads();
        local_levels<F, false>(local_coefs, local_size, seq_id, 0, k - i,
            roots_table_lv1, roots_table_lv2, mask);
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            parts[j + t] = local_coefs[t];
        }
        __syncthreads();
    }
}

template<class F>
__device__ __forceinline__ uint3 normalize_inverse(uint3 x, unsigned k, const uint3 *scalar) {
#ifdef GPUPI_OLD_NTT_SCALE
    return F::mul(x, *scalar);
#else
    if constexpr (std::is_same_v<F, CRT>) return F::mul(x, *scalar);
    return scale_inverse_power2(x, k);
#endif
}

template<class F>
__global__ void pointwise_mul(uint3 * parts_a, uint3 * parts_b, size_t total, uint3 * scalar_ptr, int k){
    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < total; j += blockDim.x * gridDim.x){
        parts_a[j] = normalize_inverse<F>(F::mul(parts_a[j], parts_b[j]), k, scalar_ptr);
    }
}

template<class F>
__global__ void pointwise_mul_broadcast(uint3 *a, const uint3 *b, size_t total,
    size_t K, const uint3 *scalar_ptr, int k) {
    for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; j < total;
         j += (size_t)blockDim.x * gridDim.x)
        a[j] = normalize_inverse<F>(F::mul(a[j], b[j & (K - 1)]), k, scalar_ptr);
}

// Keep both local forward transforms and their product in shared memory.
// When the inverse schedule uses an equal or smaller tile, do its local
// stages here as well, avoiding intermediate global-memory round trips.
template<class F, int max_local_size, bool cached_b = false, bool accumulate = false>
__global__ void fft_local_product(
    uint3 * parts_a, const uint3 * parts_b, int k, int i,
    const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2,
    size_t N, const uint3 * scalar_ptr, int backward_levels, size_t cache_stride = 0, uint32_t root_mask = 65535, const uint3 *summand = nullptr
){
    const int depth = k - i;
    const uint32_t local_size = 1u << depth;
    __shared__ uint3 a[max_local_size];
    __shared__ uint3 b[cached_b ? 1 : max_local_size];
    for (size_t j = (size_t)blockIdx.x << depth; j < (N << k);
         j += (size_t)gridDim.x << depth){
        const uint32_t seq_id = (j >> depth) & ((1u << i) - 1u);
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            a[t] = parts_a[j + t];
            if constexpr (!cached_b) b[t] = parts_b[j + t];
        }
        __syncthreads();
        local_levels<F, false>(a, local_size, seq_id, 2, depth,
            roots_table_lv1, roots_table_lv2, root_mask);
        if constexpr (!cached_b)
            local_levels<F, false>(b, local_size, seq_id, 2, depth,
                roots_table_lv1, roots_table_lv2, root_mask);
        // Fuse the innermost two levels on four consecutive coefficients.
        // The forward and inverse butterflies around the pointwise product
        // use the same thread, so no shared-memory exchange is needed here.
        for (int first = threadIdx.x * 4; first < local_size; first += blockDim.x * 4) {
            uint3 x[4], y[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x[n] = a[first + n];
                if constexpr (!cached_b) y[n] = b[first + n];
            }
            #pragma unroll
            for (int lv = 1; lv >= 0; --lv) {
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int p = t + ((t >> lv) << lv), q = p + (1 << lv);
                    const uint32_t r = ((seq_id << depth) + first + p) >> (lv + 1) << 1;
                    uint3 w = lookup_root<F>(r, roots_table_lv1, roots_table_lv2, root_mask);
                    const uint3 v = F::mul(x[q], w);
                    x[q] = F::sub(x[p], v);
                    x[p] = F::add(x[p], v);
                    if constexpr (!cached_b) {
                        const uint3 z = F::mul(y[q], w);
                        y[q] = F::sub(y[p], z);
                        y[p] = F::add(y[p], z);
                    }
                }
            }
            const size_t offset = (j >> k) * cache_stride + (j & (((size_t)1 << k) - 1));
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint3 v = cached_b ? (parts_b ? parts_b[offset + first + n] : x[n]) : y[n];
                uint3 prod = F::mul(x[n], v);
                if constexpr (accumulate) prod = F::add(prod, summand[j + first + n]);
                x[n] = normalize_inverse<F>(prod, k, scalar_ptr);
            }
            #pragma unroll
            for (int lv = 0; lv < 2; ++lv) {
                if (lv >= backward_levels) break;
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int p = t + ((t >> lv) << lv), q = p + (1 << lv);
                    uint32_t r = ((seq_id << depth) + first + p) >> (lv + 1) << 1;
                    r = __brev(-__brev(r));
                    uint3 w = lookup_root<F>(r, roots_table_lv1, roots_table_lv2, root_mask);
                    const uint3 v = F::sub(x[p], x[q]);
                    x[p] = F::add(x[p], x[q]);
                    x[q] = F::mul(v, w);
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) a[first + n] = x[n];
        }
        __syncthreads();
        local_levels<F, true>(a, local_size, seq_id, 2, backward_levels,
            roots_table_lv1, roots_table_lv2, root_mask);
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            parts_a[j + t] = a[t];
        }
        __syncthreads();
    }
}

template<class F>
__global__ void fft_level_backward(uint3 * parts, int k, int i, const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2, size_t N){
    uint32_t step = 1 << (k - 1 - i);
    uint32_t seq_len = 1 << i;
    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 1)); j += blockDim.x * gridDim.x){
        size_t offset = (j >> (k - 1 - i)) << (k - i);
        uint32_t seq_id = (j >> (k - 1 - i)) & (seq_len - 1);
        uint32_t step_id = j & (step - 1);
        uint32_t bitrev_seq_id = __brev(-__brev(seq_id * 2));
        uint3 twiddle_factor = F::mul(
            roots_table_lv1[bitrev_seq_id >> 16],
            roots_table_lv2[bitrev_seq_id & 0xffff]
        );
        uint3 u = parts[offset +        step_id];
        uint3 v = parts[offset + step + step_id];
        uint3 w = F::sub(u, v);
        u = F::add(u, v);
        v = F::mul(w, twiddle_factor);
        parts[offset +        step_id] = u;
        parts[offset + step + step_id] = v;
    }
}

template<class F>
__global__ void fft_level_backward_radix16(uint3 * parts, int k, int i, const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2, size_t N){
    i -= 3;
    uint32_t step = 1u << (k - 4 - i);
    uint32_t seq_len = 1u << i;
    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 4)); j += blockDim.x * gridDim.x){
        size_t group = j >> (k - 4 - i);
        size_t offset = group << (k - i);
        uint32_t seq_id = (uint32_t)(group & (seq_len - 1));
        uint32_t step_id = (uint32_t)(j & (step - 1));

        uint32_t bitrev_seq_id0 = __brev(-__brev(seq_id * 2));
        uint32_t bitrev_seq_id10 = __brev(-__brev(seq_id * 4 + 0));
        uint32_t bitrev_seq_id11 = __brev(-__brev(seq_id * 4 + 2));
        uint32_t bitrev_seq_id20 = __brev(-__brev(seq_id * 8 + 0));
        uint32_t bitrev_seq_id21 = __brev(-__brev(seq_id * 8 + 2));
        uint32_t bitrev_seq_id22 = __brev(-__brev(seq_id * 8 + 4));
        uint32_t bitrev_seq_id23 = __brev(-__brev(seq_id * 8 + 6));

        uint3 w0 = F::mul(roots_table_lv1[bitrev_seq_id0 >> 16], roots_table_lv2[bitrev_seq_id0 & 0xffff]);
        uint3 w10 = F::mul(roots_table_lv1[bitrev_seq_id10 >> 16], roots_table_lv2[bitrev_seq_id10 & 0xffff]);
        uint3 w11 = F::mul(roots_table_lv1[bitrev_seq_id11 >> 16], roots_table_lv2[bitrev_seq_id11 & 0xffff]);
        uint3 w20 = F::mul(roots_table_lv1[bitrev_seq_id20 >> 16], roots_table_lv2[bitrev_seq_id20 & 0xffff]);
        uint3 w21 = F::mul(roots_table_lv1[bitrev_seq_id21 >> 16], roots_table_lv2[bitrev_seq_id21 & 0xffff]);
        uint3 w22 = F::mul(roots_table_lv1[bitrev_seq_id22 >> 16], roots_table_lv2[bitrev_seq_id22 & 0xffff]);
        uint3 w23 = F::mul(roots_table_lv1[bitrev_seq_id23 >> 16], roots_table_lv2[bitrev_seq_id23 & 0xffff]);

        uint3 w3[8];
        #pragma unroll
        for (int g = 0; g < 8; g++){
            uint32_t bitrev_seq_id3 = __brev(-__brev(seq_id * 16 + g * 2));
            w3[g] = F::mul(roots_table_lv1[bitrev_seq_id3 >> 16], roots_table_lv2[bitrev_seq_id3 & 0xffff]);
        }

        size_t base = offset + step_id;

        uint3 y[16];
        #pragma unroll
        for (int t = 0; t < 16; t++){
            y[t] = parts[base + (size_t)step * t];
        }

        // stage i+3
        uint3 a[16];
        #pragma unroll
        for (int g = 0; g < 8; g++){
            int idx = g * 2;
            a[idx] = F::add(y[idx], y[idx + 1]);
            a[idx + 1] = F::mul(F::sub(y[idx], y[idx + 1]), w3[g]);
        }

        // stage i+2
        uint3 b[16];
        #pragma unroll
        for (int g = 0; g < 4; g++){
            uint3 w = (g == 0) ? w20 : (g == 1 ? w21 : (g == 2 ? w22 : w23));
            #pragma unroll
            for (int t = 0; t < 2; t++){
                int idx = g * 4 + t;
                b[idx] = F::add(a[idx], a[idx + 2]);
                b[idx + 2] = F::mul(F::sub(a[idx], a[idx + 2]), w);
            }
        }

        // stage i+1
        uint3 c[16];
        #pragma unroll
        for (int g = 0; g < 2; g++){
            uint3 w = (g == 0) ? w10 : w11;
            #pragma unroll
            for (int t = 0; t < 4; t++){
                int idx = g * 8 + t;
                c[idx] = F::add(b[idx], b[idx + 4]);
                c[idx + 4] = F::mul(F::sub(b[idx], b[idx + 4]), w);
            }
        }

        // stage i
        #pragma unroll
        for (int t = 0; t < 8; t++){
            parts[base + (size_t)step * t] = F::add(c[t], c[t + 8]);
            parts[base + (size_t)step * (t + 8)] = F::mul(F::sub(c[t], c[t + 8]), w0);
        }
    }
}

template<class F>
__global__ void fft_level_backward_radix32(
    uint3 *parts, int k, int i,
    const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2,
    size_t N
){
    __shared__ uint3 local_coefs[32][32];
    i -= 4;
    const uint32_t step = 1u << (k - 5 - i);
    const uint32_t seq_len = 1u << i;
    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 5)); j += blockDim.x * gridDim.x){
        size_t group = j >> (k - 5 - i);
        size_t offset = group << (k - i);
        uint32_t seq_id = (uint32_t)(group & (seq_len - 1));
        uint32_t step_id = (uint32_t)(j & (step - 1));

        for (int t = threadIdx.y; t < 32; t += blockDim.y){
            local_coefs[t][threadIdx.x] = parts[offset + step_id + (size_t)step * t];
        }
        __syncthreads();

        for (int lv = 0; lv <= 4; lv++){
            uint32_t stride = 1u << lv;
            for (int t = threadIdx.y; t < 16; t += blockDim.y){
                int idx = ((t >> lv) << lv) + t;
                uint32_t bitrev_seq_id = ((seq_id << (4 - lv)) | (idx >> (lv + 1))) * 2;
                bitrev_seq_id = __brev(-__brev(bitrev_seq_id));
                uint3 twiddle_factor = roots_table_lv2[bitrev_seq_id & 0xffff];
                if (bitrev_seq_id >= 65536){
                    twiddle_factor = F::mul(twiddle_factor, roots_table_lv1[bitrev_seq_id >> 16]);
                }
                uint3 u = local_coefs[idx][threadIdx.x];
                uint3 v = local_coefs[idx + stride][threadIdx.x];
                local_coefs[idx][threadIdx.x] = F::add(u, v);
                local_coefs[idx + stride][threadIdx.x] = F::mul(F::sub(u, v), twiddle_factor);
            }
            __syncthreads();
        }

        for (int t = threadIdx.y; t < 32; t += blockDim.y){
            parts[offset + step_id + (size_t)step * t] = local_coefs[t][threadIdx.x];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ ushort2 combine_carry(ushort2 a, ushort2 b){
    ushort compound = a.y + b.x;
    a.x += compound >> 2;
    if ((compound & 3) == 3){
        a.y = b.y;
    }else{
        a.y = 0;
    }
    return a;
}

template<class F>
__global__ void fft_level_backward_radix32_initial(
    uint3 *parts, int k,
    uint32_t * ret, uint32_t * workspace,
    const uint3 * __restrict__ roots_table_lv2,
    size_t N, size_t L, uint32_t stride_ret,
    const uint3 *tail = nullptr, int tail_k = 0, uint32_t wrap = 0
){
    __shared__ uint3 local_coefs[32][32];
    uint32_t step = 1u << (k - 5);
    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 5)); j += blockDim.x * gridDim.x){
        size_t group = j >> (k - 5);
        size_t offset = group << k;
        uint32_t step_id = (uint32_t)(j & (step - 1));

        for (int t = threadIdx.y; t < 32; t += blockDim.y){
            local_coefs[t][threadIdx.x] = parts[offset + step_id + (size_t)step * t];
        }
        __syncthreads();

        for (int lv = 0; lv <= 4; lv++){
            uint32_t stride = 1u << lv;
            for (int t = threadIdx.y; t < 16; t += blockDim.y){
                int idx = ((t >> lv) << lv) + t;
                uint32_t bitrev_seq_id = (idx >> (lv + 1)) * 2;
                bitrev_seq_id = __brev(-__brev(bitrev_seq_id));
                uint3 twiddle_factor = roots_table_lv2[bitrev_seq_id & 0xffff];
                uint3 u = local_coefs[idx][threadIdx.x];
                uint3 v = local_coefs[idx + stride][threadIdx.x];
                local_coefs[idx][threadIdx.x] = F::add(u, v);
                const uint3 diff = F::sub(u, v);
                local_coefs[idx + stride][threadIdx.x] = bitrev_seq_id ? F::mul(diff, twiddle_factor) : diff;
            }
            __syncthreads();
        }

        if (tail) {
            for (int t = threadIdx.y; t < 32; t += blockDim.y) {
                uint32_t idx = step_id + (size_t)step * t;
                if (idx + 1 < wrap)
                    local_coefs[t][threadIdx.x] = F::sub(local_coefs[t][threadIdx.x],
                        tail[((size_t)group << tail_k) + wrap - 2 - idx]);
            }
            __syncthreads();
        }
        if constexpr (std::is_same_v<F, CRT>) {
            for (int t = threadIdx.y; t < 32; t += blockDim.y)
                local_coefs[t][threadIdx.x] = F::output(local_coefs[t][threadIdx.x]);
            __syncthreads();
        }
        for (int t = threadIdx.y; t < 32; t += blockDim.y){
            uint32_t r0_value = local_coefs[t][threadIdx.x].x;
            uint32_t c0_value = (threadIdx.x != 0) ? local_coefs[t][threadIdx.x - 1].y : 0;
            uint32_t t0_value = (threadIdx.x > 1) ? local_coefs[t][threadIdx.x - 2].z : 0;

            uint32_t carry;
            r0_value = normalize_warp_limb(r0_value, c0_value, t0_value, threadIdx.x & 31, carry);
            uint32_t idx = step_id + (size_t)step * t;
            if (idx < L){
                ret[(size_t)group * stride_ret + idx] = r0_value;
            }
            if (threadIdx.x == 31){
                r0_value = local_coefs[t][31].y;
                uint32_t r1_value = local_coefs[t][31].z;
                r0_value = add_cc(r0_value, local_coefs[t][30].z);
                r1_value = addc_cc(r1_value, 0);
                r0_value = add_cc(r0_value, carry);
                r1_value = addc_cc(r1_value, 0);
                workspace[((size_t)group * carry_stride(k, L)) + (idx >> 4) - 1] = r0_value;
                workspace[((size_t)group * carry_stride(k, L)) + (idx >> 4)] = r1_value;
            }
        }
        __syncthreads();
    }
}

template<class F>
__global__ void fft_level_backward_radix16_initial(
    uint3 *parts, int k,
    uint32_t * ret, uint32_t * workspace,
    const uint3 * __restrict__ roots_table_lv2,
    size_t N, size_t L, uint32_t stride_ret,
    const uint3 *tail = nullptr, int tail_k = 0, uint32_t wrap = 0
){
    uint32_t step = 1u << (k - 4);
    for (size_t j = threadIdx.x + blockIdx.x * blockDim.x; j < (N << (k - 4)); j += blockDim.x * gridDim.x){
        size_t group = j >> (k - 4);
        size_t offset = group << k;
        uint32_t step_id = (uint32_t)(j & (step - 1));

        uint32_t bitrev_seq_id0 = __brev(-__brev(0));
        uint32_t bitrev_seq_id10 = __brev(-__brev(0));
        uint32_t bitrev_seq_id11 = __brev(-__brev(2));
        uint32_t bitrev_seq_id20 = __brev(-__brev(0));
        uint32_t bitrev_seq_id21 = __brev(-__brev(2));
        uint32_t bitrev_seq_id22 = __brev(-__brev(4));
        uint32_t bitrev_seq_id23 = __brev(-__brev(6));

        uint3 w0 = roots_table_lv2[bitrev_seq_id0 & 0xffff];
        uint3 w10 = roots_table_lv2[bitrev_seq_id10 & 0xffff];
        uint3 w11 = roots_table_lv2[bitrev_seq_id11 & 0xffff];
        uint3 w20 = roots_table_lv2[bitrev_seq_id20 & 0xffff];
        uint3 w21 = roots_table_lv2[bitrev_seq_id21 & 0xffff];
        uint3 w22 = roots_table_lv2[bitrev_seq_id22 & 0xffff];
        uint3 w23 = roots_table_lv2[bitrev_seq_id23 & 0xffff];

        uint3 w3[8];
        #pragma unroll
        for (int g = 0; g < 8; g++){
            uint32_t bitrev_seq_id3 = __brev(-__brev(g * 2));
            w3[g] = roots_table_lv2[bitrev_seq_id3 & 0xffff];
        }

        size_t base = offset + step_id;

        uint3 y[16];
        #pragma unroll
        for (int t = 0; t < 16; t++){
            y[t] = parts[base + (size_t)step * t];
        }

        // stage i+3
        uint3 a[16];
        #pragma unroll
        for (int g = 0; g < 8; g++){
            int idx = g * 2;
            a[idx] = F::add(y[idx], y[idx + 1]);
            a[idx + 1] = F::mul(F::sub(y[idx], y[idx + 1]), w3[g]);
        }

        // stage i+2
        uint3 b[16];
        #pragma unroll
        for (int g = 0; g < 4; g++){
            uint3 w = (g == 0) ? w20 : (g == 1 ? w21 : (g == 2 ? w22 : w23));
            #pragma unroll
            for (int t = 0; t < 2; t++){
                int idx = g * 4 + t;
                b[idx] = F::add(a[idx], a[idx + 2]);
                b[idx + 2] = F::mul(F::sub(a[idx], a[idx + 2]), w);
            }
        }

        // stage i+1
        uint3 c[16];
        #pragma unroll
        for (int g = 0; g < 2; g++){
            uint3 w = (g == 0) ? w10 : w11;
            #pragma unroll
            for (int t = 0; t < 4; t++){
                int idx = g * 8 + t;
                c[idx] = F::add(b[idx], b[idx + 4]);
                c[idx + 4] = F::mul(F::sub(b[idx], b[idx + 4]), w);
            }
        }

        uint3 d[16];

        // stage i
        #pragma unroll
        for (int t = 0; t < 8; t++){
            d[t] = F::add(c[t], c[t + 8]);
            d[t+8] = F::mul(F::sub(c[t], c[t + 8]), w0);
        }

        for (int t = 0; t < 16; t ++){
            uint3 dt = d[t];
            uint32_t coefficient_idx = step_id + (size_t)step * t;
            if (tail && coefficient_idx + 1 < wrap)
                dt = F::sub(dt, tail[((size_t)group << tail_k) + wrap - 2 - coefficient_idx]);
            dt = F::output(dt);
            uint32_t r0_value = dt.x;
            uint32_t d_prev_y = cuda::device::warp_shuffle_up<32>(dt.y, 1);
            uint32_t d_prev_z = cuda::device::warp_shuffle_up<32>(dt.z, 1);
            uint32_t d_prev2_z = cuda::device::warp_shuffle_up<32>(dt.z, 2);
            uint32_t c0_value = ((threadIdx.x & 31) != 0) ? d_prev_y : 0;
            uint32_t t0_value = ((threadIdx.x & 31) > 1) ? d_prev2_z : 0;

            uint32_t carry;
            r0_value = normalize_warp_limb(r0_value, c0_value, t0_value, threadIdx.x & 31, carry);
            uint32_t idx = step_id + (size_t)step * t;
            if (idx < L){
                ret[(size_t)group * stride_ret + idx] = r0_value;
            }
            if ((threadIdx.x & 31) == 31){
                r0_value = dt.y;
                uint32_t r1_value = dt.z;
                r0_value = add_cc(r0_value, d_prev_z);
                r1_value = addc_cc(r1_value, 0);
                r0_value = add_cc(r0_value, carry);
                r1_value = addc_cc(r1_value, 0);
                workspace[((size_t)group * carry_stride(k, L)) + (idx >> 4) - 1] = r0_value;
                workspace[((size_t)group * carry_stride(k, L)) + (idx >> 4)] = r1_value;
            }
        }
        __syncthreads();
    }
}

template<class F, int max_local_size>
__global__ void fft_level_backward_final(
    uint3 * parts, int k, int i,
    const uint3 * __restrict__ roots_table_lv1, const uint3 * __restrict__ roots_table_lv2,
    size_t N, uint32_t mask = 65535
){
    uint32_t local_size = 1u << (k - i);
    uint32_t seq_len = 1u << i;
    __shared__ uint3 local_coefs[max_local_size];
    for (size_t j = ((size_t)blockIdx.x) << (k - i); j < (N << k); j += gridDim.x << (k - i)){
        uint32_t seq_id = (j >> (k - i)) & (seq_len - 1);
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            local_coefs[t] = parts[j + t];
        }
        __syncthreads();
        local_levels<F, true>(local_coefs, local_size, seq_id, 0, k - i,
            roots_table_lv1, roots_table_lv2, mask);
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            parts[j + t] = local_coefs[t];
        }
        __syncthreads();
    }
}

template<class F>
__global__ void add3_single_block(uint3 * parts, uint32_t * ret, size_t N, int k, size_t L, uint32_t stride_ret){
    __shared__ ushort2 carryInfo[32];
    parts += ((size_t)blockIdx.x) << k;
    ret += ((size_t)blockIdx.x) * stride_ret;
    for (int idx = blockIdx.x; idx < N; idx += gridDim.x){
        ushort block_carry = 0;
        for (size_t i0 = 0; i0 < L; i0 += blockDim.x * blockDim.y * 2){
            uint32_t i = i0 + (threadIdx.y * 32 + threadIdx.x) * 2;
            uint32_t r0_value, r1_value;
            uint32_t c0_value, c1_value;
            uint32_t t0_value, t1_value;
            r0_value = F::output(parts[i]).x;
            r1_value = F::output(parts[i + 1]).x;
            c0_value = (i == 0) ? 0 : F::output(parts[i - 1]).y;
            c1_value = F::output(parts[i]).y;
            t0_value = (i <= 1) ? 0 : F::output(parts[i - 2]).z;
            t1_value = (i == 0) ? 0 : F::output(parts[i - 1]).z;
            ushort2 carry;

            r0_value = add_cc(r0_value, c0_value);
            r1_value = addc_cc(r1_value, c1_value);
            carry.x = addc(0, 0);
            r0_value = add_cc(r0_value, t0_value);
            r1_value = addc_cc(r1_value, t1_value);
            carry.x += addc(0, 0);
            add_cc(r0_value, 2);
            addc_cc(r1_value, 0);
            if (addc(0, 0)){
                carry.y = r0_value & 3;
            }else{
                carry.y = 0;
            }
            for (int delta = 1; delta < 32; delta *= 2){
                ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(carry, delta);
                if (threadIdx.x >= delta){
                    ushort compound = carry.y + carry_prev.x;
                    carry.x += compound >> 2;
                    if ((compound & 3) == 3){
                        carry.y = carry_prev.y;
                    }else{
                        carry.y = 0;
                    }
                }
            }
            if (threadIdx.x == 32 - 1){
                carryInfo[threadIdx.y] = carry;
            }
            __syncthreads();

            if (threadIdx.y == 0){
                ushort2 bc = carryInfo[threadIdx.x];
                for (int delta = 1; delta < blockDim.y; delta *= 2){
                    ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(bc, delta);
                    if (threadIdx.x >= delta){
                        ushort compound = bc.y + carry_prev.x;
                        bc.x += compound >> 2;
                        if ((compound & 3) == 3){
                            bc.y = carry_prev.y;
                        }else{
                            bc.y = 0;
                        }
                    }
                }
                ushort compound = bc.y + block_carry;
                bc.x += compound >> 2;
                bc.y = 0;
                carryInfo[threadIdx.x] = bc;
            }
            __syncthreads();

            ushort compound = carry.y + ((threadIdx.y > 0) ? carryInfo[threadIdx.y - 1].x : block_carry);
            carry.x += compound >> 2;
            carry = cuda::device::warp_shuffle_up<32, ushort2>(carry, 1);
            if (threadIdx.x == 0){
                if (threadIdx.y == 0){
                    carry.x = block_carry;
                }else{
                    carry.x = carryInfo[threadIdx.y - 1].x;
                }
            }
            r0_value = add_cc(r0_value, (uint32_t)carry.x);
            r1_value = addc_cc(r1_value, 0);

            if (i < L){
                ret[i] = r0_value;
            }
            if (i + 1 < L){
                ret[i + 1] = r1_value;
            }
            block_carry = carryInfo[31].x;
            __syncthreads();
        }
        parts += ((size_t)gridDim.x) << k;
        ret += ((size_t)stride_ret) * gridDim.x;
    }
}

__global__ void add2_combine_blocks(ushort2 * ret_carry, uint32_t N, uint32_t L){
    __shared__ ushort2 carryInfo[32];
    const int block_size = 2048;
    uint32_t blocks_per_num = (L + block_size - 1) / block_size;
    ret_carry += ((size_t)blockIdx.x) * blocks_per_num;
    for (int idx = blockIdx.x; idx < N; idx += gridDim.x){
        ushort block_carry = 0;
        for (int i0 = 0; i0 < blocks_per_num; i0 += 1024){
            int i = i0 + threadIdx.x + threadIdx.y * 32;
            ushort2 carry = (i < blocks_per_num) ? ret_carry[i] : make_ushort2(0, 0);
            for (int delta = 1; delta < 32; delta *= 2){
                ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(carry, delta);
                if (threadIdx.x >= delta){
                    ushort compound = carry.y + carry_prev.x;
                    carry.x += compound >> 2;
                    if ((compound & 3) == 3){
                        carry.y = carry_prev.y;
                    }else{
                        carry.y = 0;
                    }
                }
            }
            if (threadIdx.x == 32 - 1){
                carryInfo[threadIdx.y] = carry;
            }
            __syncthreads();
            if (threadIdx.y == 0){
                ushort2 bc = carryInfo[threadIdx.x];
                for (int delta = 1; delta < blockDim.y; delta *= 2){
                    ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(bc, delta);
                    if (threadIdx.x >= delta){
                        ushort compound = bc.y + carry_prev.x;
                        bc.x += compound >> 2;
                        if ((compound & 3) == 3){
                            bc.y = carry_prev.y;
                        }else{
                            bc.y = 0;
                        }
                    }
                }
                ushort compound = bc.y + block_carry;
                bc.x += compound >> 2;
                bc.y = 0;
                carryInfo[threadIdx.x] = bc;
            }
            __syncthreads();
            ushort compound = carry.y + ((threadIdx.y > 0) ? carryInfo[threadIdx.y - 1].x : block_carry);
            carry.x += compound >> 2;
            carry = cuda::device::warp_shuffle_up<32, ushort2>(carry, 1);
            if (threadIdx.x == 0){
                if (threadIdx.y == 0){
                    carry.x = block_carry;
                }else{
                    carry.x = carryInfo[threadIdx.y - 1].x;
                }
            }
            if (i < blocks_per_num){
                ret_carry[i] = carry;
            }
            block_carry = carryInfo[31].x;
            __syncthreads();
        }
        ret_carry += blocks_per_num * gridDim.x;
    }
}

__global__ void add2_apply_blocks(uint32_t * ret, ushort2 * ret_carry, size_t N, int k, size_t L, uint32_t stride_ret){
    __shared__ uint32_t carryInfo[32];
    const int block_size = 2048;
    uint32_t blocks_per_num = (L + block_size - 1) / block_size;
    ret_carry += ((size_t)blockIdx.y) * blocks_per_num;
    ret += ((size_t)blockIdx.y) * stride_ret;
    for (int idx = blockIdx.y; idx < N; idx += gridDim.y){
        for (size_t i0 = blockIdx.x * block_size; i0 < L; i0 += block_size * gridDim.x){       
            uint32_t block_carry = ret_carry[i0 / block_size].x;     
            if (block_carry){
                uint32_t i = i0 + (threadIdx.y * 32 + threadIdx.x) * 2;
                uint32_t r0_value = (i < L) ? ret[i] : 0;
                uint32_t r1_value = (i + 1 < L) ? ret[i + 1] : 0;
                uint32_t c0_value = (i == i0) ? block_carry : 0;
                uint32_t c1_value = 0;
                const uint32_t r0_value_old = r0_value;
                const uint32_t r1_value_old = r1_value;
                batch_mul_add_64_all_warp<32>(r0_value, r1_value, c0_value, c1_value, carryInfo);

                if (r0_value != r0_value_old || r1_value != r1_value_old || c0_value != 0u || c1_value != 0u){
                    if (i < L){
                        ret[i] = r0_value;
                    }
                    if (i + 1 < L){
                        ret[i + 1] = r1_value;
                    }
                }
                __syncthreads();
            }
        }
        ret_carry += blocks_per_num * gridDim.y;
        ret += ((size_t)stride_ret) * gridDim.y;
    }
}

__global__ void add2_reduce_blocks(uint32_t * ret, uint32_t * workspace, ushort2 * ret_carry, size_t N, int k, size_t L, uint32_t stride_ret){
    __shared__ ushort2 carryInfo[32];
    ret += ((size_t)blockIdx.y) * stride_ret;
    const int block_size = 2048;
    uint32_t blocks_per_num = (L + block_size - 1) / block_size;
    ret_carry += ((size_t)blockIdx.y) * blocks_per_num;
    workspace += (size_t)blockIdx.y * carry_stride(k, L);
    for (int idx = blockIdx.y; idx < N; idx += gridDim.y){
        for (size_t i0 = blockIdx.x * block_size; i0 < L; i0 += block_size * gridDim.x){
            uint32_t i = i0 + (threadIdx.y * 32 + threadIdx.x) * 2;
            uint32_t r0_value, r1_value;
            uint32_t c0_value, c1_value;
            r0_value = (i < L) ? ret[i] : 0;
            r1_value = (i < L - 1) ? ret[i + 1] : 0;

            c0_value = (i >= 32 && i < L && (i & 31) < 2) ? workspace[(((i >> 5) - 1) << 1) | (i & 1)] : 0;
            c1_value = (i >= 32 && i < L - 1 && ((i + 1) & 31) < 2) ? workspace[(((i >> 5) - 1) << 1) | ((i + 1) & 1)] : 0;
            ushort2 carry;

            r0_value = add_cc(r0_value, c0_value);
            r1_value = addc_cc(r1_value, c1_value);
            carry.x = addc(0, 0);
            add_cc(r0_value, 2);
            addc_cc(r1_value, 0);
            if (addc(0, 0)){
                carry.y = r0_value & 3;
            }else{
                carry.y = 0;
            }
            for (int delta = 1; delta < 32; delta *= 2){
                ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(carry, delta);
                if (threadIdx.x >= delta){
                    carry = combine_carry(carry, carry_prev);
                }
            }
            if (threadIdx.x == 32 - 1){
                carryInfo[threadIdx.y] = carry;
            }
            __syncthreads();

            if (threadIdx.y == 0){
                ushort2 bc = carryInfo[threadIdx.x];
                for (int delta = 1; delta < blockDim.y; delta *= 2){
                    ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(bc, delta);
                    if (threadIdx.x >= delta){
                        bc = combine_carry(bc, carry_prev);
                    }
                }
                if (threadIdx.x == 31){
                    ret_carry[i0 / block_size] = bc;
                }
                bc.y = 0;
                carryInfo[threadIdx.x] = bc;
            }
            __syncthreads();

            ushort compound = carry.y + ((threadIdx.y > 0) ? carryInfo[threadIdx.y - 1].x : 0);
            carry.x += compound >> 2;
            carry = cuda::device::warp_shuffle_up<32, ushort2>(carry, 1);
            if (threadIdx.x == 0){
                if (threadIdx.y == 0){
                    carry.x = 0;
                }else{
                    carry.x = carryInfo[threadIdx.y - 1].x;
                }
            }
            r0_value = add_cc(r0_value, (uint32_t)carry.x);
            r1_value = addc_cc(r1_value, 0);

            if (i < L){
                ret[i] = r0_value;
            }
            if (i + 1 < L){
                ret[i + 1] = r1_value;
            }
            __syncthreads();
        }
        ret += ((size_t)stride_ret) * gridDim.y;
        ret_carry += blocks_per_num * gridDim.y;
        workspace += (size_t)gridDim.y * carry_stride(k, L);
    }
}

__global__ void add2_single_block(uint32_t * ret, uint32_t * workspace, size_t N, int k, size_t L, uint32_t stride_ret){
    __shared__ ushort2 carryInfo[32];
    ret += ((size_t)blockIdx.x) * stride_ret;
    workspace += (size_t)blockIdx.x * carry_stride(k, L);
    for (int idx = blockIdx.x; idx < N; idx += gridDim.x){
        ushort block_carry = 0;
        for (size_t i0 = 0; i0 < L; i0 += blockDim.x * blockDim.y * 2){
            uint32_t i = i0 + (threadIdx.y * 32 + threadIdx.x) * 2;
            uint32_t r0_value, r1_value;
            uint32_t c0_value, c1_value;
            r0_value = (i < L) ? ret[i] : 0;
            r1_value = (i < L - 1) ? ret[i + 1] : 0;

            c0_value = (i >= 32 && i < L && (i & 31) < 2) ? workspace[(((i >> 5) - 1) << 1) | (i & 1)] : 0;
            c1_value = (i >= 32 && i < L - 1 && ((i + 1) & 31) < 2) ? workspace[(((i >> 5) - 1) << 1) | ((i + 1) & 1)] : 0;
            ushort2 carry;

            r0_value = add_cc(r0_value, c0_value);
            r1_value = addc_cc(r1_value, c1_value);
            carry.x = addc(0, 0);
            add_cc(r0_value, 2);
            addc_cc(r1_value, 0);
            if (addc(0, 0)){
                carry.y = r0_value & 3;
            }else{
                carry.y = 0;
            }
            for (int delta = 1; delta < 32; delta *= 2){
                ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(carry, delta);
                if (threadIdx.x >= delta){
                    ushort compound = carry.y + carry_prev.x;
                    carry.x += compound >> 2;
                    if ((compound & 3) == 3){
                        carry.y = carry_prev.y;
                    }else{
                        carry.y = 0;
                    }
                }
            }
            if (threadIdx.x == 32 - 1){
                carryInfo[threadIdx.y] = carry;
            }
            __syncthreads();

            if (threadIdx.y == 0){
                ushort2 bc = carryInfo[threadIdx.x];
                for (int delta = 1; delta < blockDim.y; delta *= 2){
                    ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(bc, delta);
                    if (threadIdx.x >= delta){
                        ushort compound = bc.y + carry_prev.x;
                        bc.x += compound >> 2;
                        if ((compound & 3) == 3){
                            bc.y = carry_prev.y;
                        }else{
                            bc.y = 0;
                        }
                    }
                }
                ushort compound = bc.y + block_carry;
                bc.x += compound >> 2;
                bc.y = 0;
                carryInfo[threadIdx.x] = bc;
            }
            __syncthreads();

            ushort compound = carry.y + ((threadIdx.y > 0) ? carryInfo[threadIdx.y - 1].x : block_carry);
            carry.x += compound >> 2;
            carry = cuda::device::warp_shuffle_up<32, ushort2>(carry, 1);
            if (threadIdx.x == 0){
                if (threadIdx.y == 0){
                    carry.x = block_carry;
                }else{
                    carry.x = carryInfo[threadIdx.y - 1].x;
                }
            }
            r0_value = add_cc(r0_value, (uint32_t)carry.x);
            r1_value = addc_cc(r1_value, 0);

            if (i < L){
                ret[i] = r0_value;
            }
            if (i + 1 < L){
                ret[i + 1] = r1_value;
            }
            block_carry = carryInfo[31].x;
            __syncthreads();
        }
        ret += ((size_t)stride_ret) * gridDim.x;
        workspace += (size_t)gridDim.x * carry_stride(k, L);
    }
}

template<class F, int max_local_size, bool broadcast_b = false>
__global__ void mul_fft_local(uint32_t * A, uint32_t * B, uint32_t * ret, const uint3 * __restrict__ roots_table_lv2, uint3 * inv2n, uint32_t N, uint32_t L_a, uint32_t L_b, uint32_t stride_A, uint32_t stride_B, uint32_t stride_ret, int k, const uint3 *cached_b = nullptr){
    __shared__ uint3 local_coefs_a[max_local_size], local_coefs_b[max_local_size];
    //__shared__ ushort2 carry_prop[32];
    ushort2 * carry_prop = (ushort2 *)local_coefs_b;
    uint32_t local_size = 1u << k;
    size_t L = L_a + L_b;
    A += ((size_t)blockIdx.x) * stride_A;
    B += ((size_t)blockIdx.x) * stride_B;
    ret += ((size_t)blockIdx.x) * stride_ret;
    for (uint32_t j = blockIdx.x; j < N; j += gridDim.x){
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            local_coefs_a[t] = F::input((t < L_a) ? A[t] : 0);
            local_coefs_b[t] = broadcast_b ? cached_b[t] : F::input((t < L_b) ? B[t] : 0);
        }
        __syncthreads();
        local_levels<F, false>(local_coefs_a, local_size, 0, 0, k, nullptr, roots_table_lv2, 65535);
        if constexpr (!broadcast_b)
            local_levels<F, false>(local_coefs_b, local_size, 0, 0, k, nullptr, roots_table_lv2, 65535);
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            local_coefs_a[t] = normalize_inverse<F>(F::mul(local_coefs_a[t], local_coefs_b[t]), k, inv2n);
        }
        __syncthreads();
        local_levels<F, true>(local_coefs_a, local_size, 0, 0, k, nullptr, roots_table_lv2, 65535);
        if constexpr (std::is_same_v<F, CRT>) {
            for (int t = threadIdx.x; t < local_size; t += blockDim.x)
                local_coefs_a[t] = F::output(local_coefs_a[t]);
            __syncthreads();
        }
        uint32_t r0_value, r1_value;
        uint32_t c0_value, c1_value;
        uint32_t t0_value, t1_value;
        uint32_t block_carry = 0;
        for (int t = threadIdx.x * 2; t < local_size; t += blockDim.x * 2){
            r0_value = local_coefs_a[t].x;
            r1_value = local_coefs_a[t + 1].x;
            c0_value = (t == 0) ? 0 : local_coefs_a[t - 1].y;
            c1_value = local_coefs_a[t].y;
            t0_value = (t <= 1) ? 0 : local_coefs_a[t - 2].z;
            t1_value = (t == 0) ? 0 : local_coefs_a[t - 1].z;
            ushort2 carry;

            r0_value = add_cc(r0_value, c0_value);
            r1_value = addc_cc(r1_value, c1_value);
            carry.x = addc(0, 0);
            r0_value = add_cc(r0_value, t0_value);
            r1_value = addc_cc(r1_value, t1_value);
            carry.x += addc(0, 0);
            add_cc(r0_value, 2);
            addc_cc(r1_value, 0);
            if (addc(0, 0)){
                carry.y = r0_value & 3;
            }else{
                carry.y = 0;
            }
            for (int delta = 1; delta < 32; delta *= 2){
                ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(carry, delta);
                if ((threadIdx.x & 31) >= delta){
                    ushort compound = carry.y + carry_prev.x;
                    carry.x += compound >> 2;
                    if ((compound & 3) == 3){
                        carry.y = carry_prev.y;
                    }else{
                        carry.y = 0;
                    }
                }
            }
            if ((threadIdx.x & 31) == 32 - 1){
                carry_prop[threadIdx.x >> 5] = carry;
            }
            __syncthreads();

            if (threadIdx.x < 32){
                const uint32_t warp_count = blockDim.x >> 5;
                ushort2 bc = (threadIdx.x < warp_count) ? carry_prop[threadIdx.x] : make_ushort2(0, 0);
                for (int delta = 1; delta < warp_count; delta *= 2){
                    ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(bc, delta);
                    if (threadIdx.x >= delta){
                        ushort compound = bc.y + carry_prev.x;
                        bc.x += compound >> 2;
                        if ((compound & 3) == 3){
                            bc.y = carry_prev.y;
                        }else{
                            bc.y = 0;
                        }
                    }
                }
                ushort compound = bc.y + block_carry;
                bc.x += compound >> 2;
                bc.y = 0;
                if (threadIdx.x < warp_count){
                    carry_prop[threadIdx.x] = bc;
                }
            }
            __syncthreads();

            ushort compound = carry.y + ((threadIdx.x >= 32) ? carry_prop[(threadIdx.x >> 5) - 1].x : block_carry);
            carry.x += compound >> 2;
            carry = cuda::device::warp_shuffle_up<32, ushort2>(carry, 1);
            if ((threadIdx.x & 31) == 0){
                if (threadIdx.x == 0){
                    carry.x = block_carry;
                }else{
                    carry.x = carry_prop[(threadIdx.x >> 5) - 1].x;
                }
            }
            r0_value = add_cc(r0_value, (uint32_t)carry.x);
            r1_value = addc_cc(r1_value, 0);

            if (t < L){
                ret[t] = r0_value;
            }
            if (t + 1 < L){
                ret[t + 1] = r1_value;
            }
            block_carry = carry_prop[(blockDim.x >> 5) - 1].x;
            __syncthreads();
        }

        A += ((size_t)gridDim.x) * stride_A;
        B += ((size_t)gridDim.x) * stride_B;
        ret += ((size_t)gridDim.x) * stride_ret;
    }
}

template<class F, int max_local_size>
__global__ void mul_fft_local_spill(uint32_t * A, uint32_t * B, uint32_t * ret, uint3 * workspace, const uint3 * __restrict__ roots_table_lv2, uint3 * inv2n, uint32_t N, uint32_t L_a, uint32_t L_b, uint32_t stride_A, uint32_t stride_B, uint32_t stride_ret, int k){
    __shared__ uint3 local_coefs_a[max_local_size];
    ushort2 * carry_prop = (ushort2 *)local_coefs_a;
    uint32_t local_size = 1u << k;
    size_t L = L_a + L_b;
    A += ((size_t)blockIdx.x) * stride_A;
    B += ((size_t)blockIdx.x) * stride_B;
    ret += ((size_t)blockIdx.x) * stride_ret;
    workspace += ((size_t)blockIdx.x) * local_size;
    for (uint32_t j = blockIdx.x; j < N; j += gridDim.x){
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            local_coefs_a[t] = F::input((t < L_a) ? A[t] : 0);
        }
        __syncthreads();
        local_levels<F, false>(local_coefs_a, local_size, 0, 0, k, nullptr, roots_table_lv2, 65535);
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            workspace[t] = local_coefs_a[t];
        }
        __syncthreads();
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            local_coefs_a[t] = F::input((t < L_b) ? B[t] : 0);
        }
        __syncthreads();
        local_levels<F, false>(local_coefs_a, local_size, 0, 0, k, nullptr, roots_table_lv2, 65535);
        __syncthreads();
        for (int t = threadIdx.x; t < local_size; t += blockDim.x){
            local_coefs_a[t] = normalize_inverse<F>(F::mul(local_coefs_a[t], workspace[t]), k, inv2n);
        }
        __syncthreads();
        local_levels<F, true>(local_coefs_a, local_size, 0, 0, k, nullptr, roots_table_lv2, 65535);
        if constexpr (std::is_same_v<F, CRT>) {
            for (int t = threadIdx.x; t < local_size; t += blockDim.x)
                local_coefs_a[t] = F::output(local_coefs_a[t]);
            __syncthreads();
        }
        uint32_t r0_value, r1_value;
        uint32_t c0_value, c1_value;
        uint32_t t0_value, t1_value;
        uint32_t block_carry = 0;
        for (int t = threadIdx.x * 2; t < local_size; t += blockDim.x * 2){
            r0_value = local_coefs_a[t].x;
            r1_value = local_coefs_a[t + 1].x;
            c0_value = (t == 0) ? 0 : local_coefs_a[t - 1].y;
            c1_value = local_coefs_a[t].y;
            t0_value = (t <= 1) ? 0 : local_coefs_a[t - 2].z;
            t1_value = (t == 0) ? 0 : local_coefs_a[t - 1].z;
            __syncthreads();
            ushort2 carry;

            r0_value = add_cc(r0_value, c0_value);
            r1_value = addc_cc(r1_value, c1_value);
            carry.x = addc(0, 0);
            r0_value = add_cc(r0_value, t0_value);
            r1_value = addc_cc(r1_value, t1_value);
            carry.x += addc(0, 0);
            add_cc(r0_value, 2);
            addc_cc(r1_value, 0);
            if (addc(0, 0)){
                carry.y = r0_value & 3;
            }else{
                carry.y = 0;
            }
            for (int delta = 1; delta < 32; delta *= 2){
                ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(carry, delta);
                if ((threadIdx.x & 31) >= delta){
                    ushort compound = carry.y + carry_prev.x;
                    carry.x += compound >> 2;
                    if ((compound & 3) == 3){
                        carry.y = carry_prev.y;
                    }else{
                        carry.y = 0;
                    }
                }
            }
            if ((threadIdx.x & 31) == 32 - 1){
                carry_prop[threadIdx.x >> 5] = carry;
            }
            __syncthreads();

            if (threadIdx.x < 32){
                ushort2 bc = carry_prop[threadIdx.x];
                for (int delta = 1; delta < blockDim.x >> 5; delta *= 2){
                    ushort2 carry_prev = cuda::device::warp_shuffle_up<32, ushort2>(bc, delta);
                    if (threadIdx.x >= delta){
                        ushort compound = bc.y + carry_prev.x;
                        bc.x += compound >> 2;
                        if ((compound & 3) == 3){
                            bc.y = carry_prev.y;
                        }else{
                            bc.y = 0;
                        }
                    }
                }
                ushort compound = bc.y + block_carry;
                bc.x += compound >> 2;
                bc.y = 0;
                carry_prop[threadIdx.x] = bc;
            }
            __syncthreads();

            ushort compound = carry.y + ((threadIdx.x >= 32) ? carry_prop[(threadIdx.x >> 5) - 1].x : block_carry);
            carry.x += compound >> 2;
            carry = cuda::device::warp_shuffle_up<32, ushort2>(carry, 1);
            if ((threadIdx.x & 31) == 0){
                if (threadIdx.x == 0){
                    carry.x = block_carry;
                }else{
                    carry.x = carry_prop[(threadIdx.x >> 5) - 1].x;
                }
            }
            r0_value = add_cc(r0_value, (uint32_t)carry.x);
            r1_value = addc_cc(r1_value, 0);

            if (t < L){
                ret[t] = r0_value;
            }
            if (t + 1 < L){
                ret[t + 1] = r1_value;
            }
            block_carry = carry_prop[(blockDim.x >> 5) - 1].x;
            __syncthreads();
        }

        A += ((size_t)gridDim.x) * stride_A;
        B += ((size_t)gridDim.x) * stride_B;
        ret += ((size_t)gridDim.x) * stride_ret;
    }
}

static uint32_t cyclic_wrap(size_t L, uint32_t La, uint32_t Lb);

static uint32_t get_N_max(uint32_t N, uint32_t L_a, uint32_t L_b){
    size_t L = (size_t)L_a + (size_t)L_b;
    size_t K = 1;
    while (K < L){
        K <<= 1;
    }
    if (K <= 2048){
        return N;
    }
    size_t cache_coefs = 6000000;
    if (const char *value = std::getenv("GPUPI_CACHE_COEFS")) {
        cache_coefs = std::strtoull(value, nullptr, 10);
        cache_coefs = max((size_t)65536, min((size_t)64000000, cache_coefs));
    }
    size_t transform_coefs = K;
    if (!std::getenv("GPUPI_OLD_BATCHING")) {
        uint32_t wrap = cyclic_wrap(L, L_a, L_b);
        if (wrap) {
            size_t tail = 2;
            while (tail < (size_t)wrap * 2) tail *= 2;
            transform_coefs = K / 2 + tail;
        }
    }
    uint32_t cache_limit = max(cache_coefs / transform_coefs, (size_t)1);
    if (K == 4096){
        cache_limit = 8000000 / K;
    }
    
    if (N >= cache_limit){
        N = cache_limit;
    }
    return max(1, N);
}

enum FFTScheduleOp {
    FFT_SCHEDULE_LOCAL = 0,
    FFT_SCHEDULE_RADIX16 = 1,
    FFT_SCHEDULE_RADIX32 = 2,
    FFT_SCHEDULE_RADIX256 = 3,
    FFT_SCHEDULE_RADIX16_INITIAL = 4,
    FFT_SCHEDULE_RADIX32_INITIAL = 5,
};

static int forward_schedule_op(int k, int i, bool cached = false){
    // Match the inverse tiles and keep their first stages fused with products.
    if (cached && (k == 16 || k == 17) && !std::getenv("GPUPI_OLD_CACHED_ALIGN"))
        return i == 0 ? FFT_SCHEDULE_RADIX32 : FFT_SCHEDULE_LOCAL;
    if (cached && k == 25 && !std::getenv("GPUPI_OLD_CACHED_TILE")) {
        if (i == 0) return FFT_SCHEDULE_RADIX32;
        if (i == 5) return FFT_SCHEDULE_RADIX256;
        return FFT_SCHEDULE_LOCAL;
    }
    // Align the final forward tile with the inverse tile so multiplication
    // and the first inverse stages stay in shared memory.
    if ((k == 24 || k == 28) && !std::getenv("GPUPI_OLD_MEDIUM_SCHEDULE")) {
        if (i == 0) return FFT_SCHEDULE_RADIX256;
        if (i == 8 || (k == 28 && i == 13)) return FFT_SCHEDULE_RADIX32;
        return FFT_SCHEDULE_LOCAL;
    }
    if (k >= 29 && !std::getenv("GPUPI_OLD_LARGE_SCHEDULE")) {
        if (i == 0 || i == 8) return FFT_SCHEDULE_RADIX256;
        if (i == 16) return FFT_SCHEDULE_RADIX32;
        return FFT_SCHEDULE_LOCAL;
    }
    if (k - i <= 12){
        return FFT_SCHEDULE_LOCAL;
    }
    if (k < 14 || k > 28){
        if (k >= 23){
            return FFT_SCHEDULE_RADIX256;
        }
        if (k >= 22 || (i != 0 && k - i == 16)){
            return FFT_SCHEDULE_RADIX32;
        }
        return FFT_SCHEDULE_RADIX16;
    }
    if (k == 14){
        return (i == 0) ? FFT_SCHEDULE_RADIX16 : FFT_SCHEDULE_LOCAL;
    }
    if (k == 15){
        return (i == 0) ? FFT_SCHEDULE_RADIX32 : FFT_SCHEDULE_LOCAL;
    }
    if (k <= 20){
        return (i == 0) ? FFT_SCHEDULE_RADIX256 : FFT_SCHEDULE_LOCAL;
    }
    if (k <= 23){
        if (i == 0){
            return FFT_SCHEDULE_RADIX32;
        }
        if (i == 5){
            return FFT_SCHEDULE_RADIX256;
        }
        return FFT_SCHEDULE_LOCAL;
    }
    if (i == 0 || i == 8){
        return FFT_SCHEDULE_RADIX256;
    }
    return FFT_SCHEDULE_LOCAL;
}

static int backward_schedule_local_start(int k){
    if (k >= 29 && !std::getenv("GPUPI_OLD_LARGE_SCHEDULE")) return 21;
    if (k < 14 || k > 28){
        bool use_path_5 = k >= 24;
        int i0 = max(0, k - 12);
        if (use_path_5){
            i0 += (100 - i0) % 5;
        }else{
            i0 += (4 - i0) & 3;
        }
        return i0;
    }
    if (k == 14){
        return 4;
    }
    if (k <= 17){
        return 5;
    }
    if (k == 18){
        return 9;
    }
    if (k == 19){
        return 10;
    }
    if (k == 20){
        return 12;
    }
    if (k <= 25){
        return 13;
    }
    return 18;
}

static int backward_schedule_op(int k, int i){
    if (k >= 29 && !std::getenv("GPUPI_OLD_LARGE_SCHEDULE"))
        return i == 4 ? FFT_SCHEDULE_RADIX32_INITIAL : FFT_SCHEDULE_RADIX256;
    if (k < 14 || k > 28){
        bool use_path_5 = k >= 24;
        if (use_path_5){
            return (i - 4 != 0) ? FFT_SCHEDULE_RADIX32 : FFT_SCHEDULE_RADIX32_INITIAL;
        }
        return (i - 3 != 0) ? FFT_SCHEDULE_RADIX16 : FFT_SCHEDULE_RADIX16_INITIAL;
    }
    switch (k){
        case 14:
            return FFT_SCHEDULE_RADIX16_INITIAL;
        case 15:
        case 16:
        case 17:
            return FFT_SCHEDULE_RADIX32_INITIAL;
        case 18:
            return (i == 8) ? FFT_SCHEDULE_RADIX16 : FFT_SCHEDULE_RADIX32_INITIAL;
        case 19:
            return (i == 9) ? FFT_SCHEDULE_RADIX32 : FFT_SCHEDULE_RADIX32_INITIAL;
        case 20:
            return (i == 11) ? FFT_SCHEDULE_RADIX256 : FFT_SCHEDULE_RADIX16_INITIAL;
        case 21:
        case 22:
        case 23:
        case 24:
        case 25:
            return (i == 12) ? FFT_SCHEDULE_RADIX256 : FFT_SCHEDULE_RADIX32_INITIAL;
        default:
            if (i == 17){
                return FFT_SCHEDULE_RADIX32;
            }
            if (i == 12){
                return FFT_SCHEDULE_RADIX256;
            }
            return FFT_SCHEDULE_RADIX32_INITIAL;
    }
}

// A product just beyond a power of two can use a cyclic transform of
// half the padded size. Its wrapped tail is the low part of a much smaller
// product of reversed high limbs. Recover coefficients exactly modulo p,
// then use the same full-width carry scan as for a linear convolution.
static uint32_t cyclic_wrap(size_t L, uint32_t La, uint32_t Lb) {
    if (std::getenv("GPUPI_LINEAR_NTT")) return 0;
    size_t K = 1;
    while (K * 2 < L) K *= 2;
    return K >= 16384 && La <= K && Lb <= K && L > K && L - K <= K / 4 ? (uint32_t)(L - K) : 0;
}

template<class F>
__global__ void fill_reverse_tail(const uint32_t *A, const uint32_t *B,
    uint3 *parts, uint32_t N, uint32_t La, uint32_t Lb,
    uint32_t sa, uint32_t sb, uint32_t wrap, int k) {
    size_t T = (size_t)1 << k;
    for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         j < (size_t)N * 2 * T; j += (size_t)gridDim.x * blockDim.x) {
        size_t row = j >> k;
        uint32_t i = j & (T - 1);
        uint32_t value = 0;
        if (i + 1 < wrap) {
            if (row < N) value = A[row * sa + La - 1 - i];
            else value = B[(row - N) * sb + Lb - 1 - i];
        }
        parts[j] = F::input(value);
    }
}

template<class F>
static void compute_reverse_tail(const uint32_t *A, const uint32_t *B,
    uint3 *parts, uint32_t N, uint32_t La, uint32_t Lb,
    uint32_t sa, uint32_t sb, uint32_t wrap, int k, NTTPrecomputedTables t) {
    size_t T = (size_t)1 << k;
    // wrap-1 high coefficients need recovery. A one-limb wrap has
    // no nonzero coefficient above K, so only carry emission is needed.
    if (wrap == 1) return;
    if (k < 16)
        fill_reverse_tail<F><<<min((size_t)65535, (N * 2 * T + 255) / 256), 256>>>(
            A, B, parts, N, La, Lb, sa, sb, wrap, k);
    // Reverse the same schedule for the inverse. Its local transform
    // and pointwise product can then share the forward tile.
    int radix_levels[8];
    int count = 0, i = 0;
    if (k >= 16) {
        const size_t rows = (size_t)2 * N;
        fft_radix256<F, false, true, true><<<min((size_t)65536, rows << (k - 12)), dim3(16, 32), 49152>>>(
            parts, k, 0, t.roots_table_lv1, t.roots_table_lv2, rows,
            A + La - 1, B + Lb - 1, wrap - 1, wrap - 1, sa, sb);
        radix_levels[count++] = 8;
        i = 8;
    }
    while (k - i > 11) {
        const int op = forward_schedule_op(k, i);
        const int levels = op == FFT_SCHEDULE_RADIX256 ? 8 :
                           op == FFT_SCHEDULE_RADIX32 ? 5 : 4;
        const size_t rows = (size_t)2 * N;
        if (levels == 8) {
            fft_radix256<F, false><<<min((size_t)65536, rows << (k - 12)), dim3(16, 32), 49152>>>(
                parts, k, i, t.roots_table_lv1, t.roots_table_lv2, rows);
        } else if (levels == 5) {
            fft_level_forward_radix32<F><<<min((size_t)65536, rows << (k - 10)), dim3(32, 8)>>>(
                parts, k, i, t.roots_table_lv1, t.roots_table_lv2, rows);
        } else {
            fft_level_forward_radix16<F><<<min((size_t)65536, rows << (k - 10)), 64>>>(
                parts, k, i, t.roots_table_lv1, t.roots_table_lv2, rows);
        }
        radix_levels[count++] = levels;
        i += levels;
    }
    const size_t blocks = min((size_t)65536, (size_t)N << i);
    const int depth = k - i;
    if (depth <= 10)
        fft_local_product<F, 1024><<<blocks, min(256, 1 << (depth - 1))>>>(parts, parts + N * T,
            k, i, t.roots_table_lv1, t.local_roots(), N, t.inv2n_table + k, depth, 0, t.local_mask());
    else
        fft_local_product<F, 2048><<<blocks, 512>>>(parts, parts + N * T,
            k, i, t.roots_table_lv1, t.local_roots(), N, t.inv2n_table + k, depth, 0, t.local_mask());
    while (count) {
        const int levels = radix_levels[--count];
        if (levels == 8) {
            const size_t blocks = min((size_t)65536, (size_t)N << (k - 12));
            if (i == 8)
                fft_radix256<F, true, false, false, true><<<blocks, dim3(16, 32), 49152>>>(
                    parts, k, i - 1, t.roots_table_lv1, t.roots_table_lv2, N,
                    nullptr, nullptr, wrap - 1);
            else
                fft_radix256<F, true><<<blocks, dim3(16, 32), 49152>>>(
                    parts, k, i - 1, t.roots_table_lv1, t.roots_table_lv2, N);
        } else if (levels == 5) {
            fft_level_backward_radix32<F><<<min((size_t)65536, (size_t)N << (k - 10)), dim3(32, 8)>>>(
                parts, k, i - 1, t.roots_table_lv1, t.roots_table_lv2, N);
        } else {
            fft_level_backward_radix16<F><<<min((size_t)65536, (size_t)N << (k - 10)), 64>>>(
                parts, k, i - 1, t.roots_table_lv1, t.roots_table_lv2, N);
        }
        i -= levels;
    }
}

template<class F>
__global__ void emit_unwrapped_tail(const uint3 *tail, int tail_k, uint32_t wrap,
    uint32_t *ret, uint32_t *workspace, uint32_t N, int k, size_t L, uint32_t sr) {
    size_t padded = ((size_t)wrap + 31) & ~(size_t)31;
    for (size_t j=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
         j<(size_t)N*padded; j+=(size_t)gridDim.x*blockDim.x) {
        size_t row=j/padded;
        uint32_t i=j%padded;
        uint3 v=i+1<wrap?tail[(row<<tail_k)+wrap-2-i]:make_uint3(0,0,0);
        v = F::output(v);
        uint32_t py=__shfl_up_sync(0xffffffffu,v.y,1);
        uint32_t pz=__shfl_up_sync(0xffffffffu,v.z,1);
        uint32_t ppz=__shfl_up_sync(0xffffffffu,v.z,2);
        uint32_t lane=threadIdx.x&31;
        uint32_t carry;
        uint32_t r = normalize_warp_limb(v.x, lane ? py : 0, lane>1 ? ppz : 0, lane, carry);
        size_t idx=((size_t)1<<k)+i;
        if(idx<L)ret[row*sr+idx]=r;
        if(lane==31){
            uint32_t lo=add_cc(v.y,pz);uint32_t hi=addc(v.z,0);
            lo=add_cc(lo,carry);hi=addc(hi,0);
            workspace[row*carry_stride(k,L)+(idx>>4)-1]=lo;
            workspace[row*carry_stride(k,L)+(idx>>4)]=hi;
        }
    }
}

template<class F>
__global__ void fill_broadcast(const uint32_t *B, uint32_t L_b, uint3 *parts, uint32_t K) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < K; i += blockDim.x * gridDim.x)
        parts[i] = F::input(i < L_b ? B[i] : 0);
}

// A broadcast multiplier is transformed once and kept outside the per-batch scratch.
template<class F>
static void forward_broadcast(uint32_t *B, uint32_t L_b, uint3 *parts,
    int k, NTTPrecomputedTables tables, uint32_t N = 1, uint32_t stride_B = 0) {
    if (k <= 12) fill_broadcast<F><<<((1u << k) + 255) / 256, 256>>>(B, L_b, parts, 1u << k);
    for (int i = 0; i < k;) {
        const int op = tables.finish256 && ((k >= 16 && k <= 20) || (k >= 24 && k <= 28))
            ? (k - i > 12 ? FFT_SCHEDULE_RADIX256 : FFT_SCHEDULE_LOCAL)
            : forward_schedule_op(k, i);
        if (op == FFT_SCHEDULE_LOCAL) {
            const int local = 1 << (k - i);
            const int blocks = min((size_t)N << i, (size_t)65536);
            if (local <= 1024)
                fft_level_forward_final<F, 1024><<<blocks, min(local / 4, 256)>>>(
                    parts, k, i, tables.roots_table_lv1, tables.local_roots(), N, tables.local_mask());
            else if (local <= 2048)
                fft_level_forward_final<F, 2048><<<blocks, 256>>>(
                    parts, k, i, tables.roots_table_lv1, tables.local_roots(), N, tables.local_mask());
            else
                fft_level_forward_final<F, 4096><<<blocks, 512>>>(
                    parts, k, i, tables.roots_table_lv1, tables.local_roots(), N, tables.local_mask());
            break;
        }
        if (op == FFT_SCHEDULE_RADIX256) {
            const int blocks = min((size_t)N << (k - 11), (size_t)65536);
            if (i == 0)
                fft_radix256<F, false, true><<<blocks, dim3(16, 32), 49152>>>(
                    parts, k, i, tables.roots_table_lv1, tables.roots_table_lv2, N,
                    B, B, L_b, L_b, stride_B, stride_B, true);
            else
                fft_radix256<F, false><<<blocks, dim3(16, 32), 49152>>>(
                    parts, k, i, tables.roots_table_lv1, tables.roots_table_lv2, N);
            i += 8;
        } else if (op == FFT_SCHEDULE_RADIX32) {
            const int blocks = min((size_t)N << (k - 9), (size_t)65536);
            if (i == 0)
                fft_level_forward_radix32_initial<F><<<blocks, dim3(32, 8)>>>(
                    B, B, parts, k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                    N, L_b, L_b, stride_B, stride_B, true);
            else
                fft_level_forward_radix32<F><<<blocks, dim3(32, 8)>>>(
                    parts, k, i, tables.roots_table_lv1, tables.roots_table_lv2, N);
            i += 5;
        } else {
            const int blocks = min((size_t)N << (k - 9), (size_t)65536);
            if (i == 0)
                fft_level_forward_radix16_initial<F><<<blocks, 64>>>(
                    B, B, parts, k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                    N, L_b, L_b, stride_B, stride_B, true);
            else
                fft_level_forward_radix16<F><<<blocks, 64>>>(
                    parts, k, i, tables.roots_table_lv1, tables.roots_table_lv2, N);
            i += 4;
        }
    }
}

// With a pretransformed B, its former N*K scratch region only needs the
// compact carry summaries. Keep reversed-tail scratch after those summaries.
static size_t cached_carry_bytes(uint32_t N, int k, size_t L) {
    size_t bytes = (size_t)N * carry_stride(k, L) * sizeof(uint32_t);
    return (bytes + sizeof(uint3) - 1) / sizeof(uint3) * sizeof(uint3);
}

static size_t cached_scratch_size(uint32_t N, uint32_t La, uint32_t Lb) {
    size_t L = (size_t)La + Lb, K = 1, T = 0;
    int k = 0; while (K < L) { K *= 2; ++k; }
    uint32_t wrap = cyclic_wrap(L, La, Lb);
    if (wrap) {
        K /= 2; --k; T = 2;
        while (T < (size_t)wrap * 2) T *= 2;
    }
    return (size_t)N * (K + 2*T) * sizeof(uint3) + cached_carry_bytes(N, k, L);
}

template<class F>
static void batch_mul_ntt_impl(
    uint32_t * A,
    uint32_t * B,
    uint32_t * ret,
    uint32_t * workspace,
    NTTPrecomputedTables tables,
    uint32_t N_total,
    uint32_t L_a,
    uint32_t L_b,
    uint32_t stride_A,
    uint32_t stride_B,
    uint32_t stride_ret,
    uint3 *cached_b = nullptr, size_t cache_stride = 0, const uint3 *summand = nullptr, uint32_t sum_length = 0
){
    size_t L = summand ? sum_length : ((size_t)L_a) + L_b;
    size_t K = 1;
    int k = 0;
    while (K < L){
        K = K * 2;
        k++;
    }

    const uint32_t wrap = summand ? 0 : cyclic_wrap(L, L_a, L_b);
    int tail_k = 1;
    if (wrap) {
        K >>= 1; --k;
        while (((size_t)1 << tail_k) < (size_t)wrap * 2) ++tail_k;
    }

    if (k >= 6 && k <= 11 && stride_B == 0 && N_total > 1 &&
        !std::getenv("GPUPI_OLD_SMALL_BROADCAST")) {
        uint3 *cached = reinterpret_cast<uint3 *>(workspace);
        forward_broadcast<F>(B, L_b, cached, k, tables);
        if (k <= 9)
            mul_fft_local<F, 512, true><<<min(N_total, 65536), (1 << k) / 2>>>(
                A, B, ret, tables.roots_table_lv2, tables.inv2n_table + k,
                N_total, L_a, L_b, stride_A, stride_B, stride_ret, k, cached);
        else if (k == 10)
            mul_fft_local<F, 1024, true><<<min(N_total, 65536), 256>>>(
                A, B, ret, tables.roots_table_lv2, tables.inv2n_table + k,
                N_total, L_a, L_b, stride_A, stride_B, stride_ret, k, cached);
        else
            mul_fft_local<F, 2048, true><<<min(N_total, 65536), 512>>>(
                A, B, ret, tables.roots_table_lv2, tables.inv2n_table + k,
                N_total, L_a, L_b, stride_A, stride_B, stride_ret, k, cached);
        return;
    }

    if (k <= 9){
        mul_fft_local<F, 512><<<min(N_total, 65536), max(1, (1 << k) >> 1)>>>(
            A, B, ret, tables.roots_table_lv2, tables.inv2n_table + k, N_total, L_a, L_b, stride_A, stride_B, stride_ret, k
        );
        return;
    }
    if (k == 10){
        mul_fft_local<F, 1024><<<min(N_total, 65536), 256>>>(
            A, B, ret, tables.roots_table_lv2, tables.inv2n_table + k, N_total, L_a, L_b, stride_A, stride_B, stride_ret, k
        );
        return;
    }
    if (k == 11){
        mul_fft_local<F, 2048><<<min(N_total, 65536), 512>>>(
            A, B, ret, tables.roots_table_lv2, tables.inv2n_table + k, N_total, L_a, L_b, stride_A, stride_B, stride_ret, k
        );
        return;
    }

    uint32_t N_batch = get_N_max(N_total, L_a, L_b);

    if (k == 12){
        mul_fft_local_spill<F, 4096><<<N_batch, 512>>>(
            A, B, ret, reinterpret_cast<uint3 *>(workspace), tables.roots_table_lv2, tables.inv2n_table + k, N_total, L_a, L_b, stride_A, stride_B, stride_ret, k
        );
        return;
    }

    // Squaring needs only one forward transform. Keep parts_b as scratch for
    // the inverse transform's carry reconstruction.
    const bool square = !cached_b && A == B && L_a == L_b && stride_A == stride_B;
    const bool broadcast = !cached_b && !square && stride_B == 0 && N_total > 1 &&
        !std::getenv("GPUPI_OLD_BROADCAST");
    const bool cached = broadcast || cached_b != nullptr;
    uint3 *broadcast_parts = nullptr;
    if (broadcast) {
        broadcast_parts = reinterpret_cast<uint3 *>(workspace) +
            batch_mul_ntt_workspace_size(N_total, L_a, L_b) / sizeof(uint3) - K;
        forward_broadcast<F>(B, L_b, broadcast_parts, k, tables);
    }
    for (uint32_t ni = 0; ni < N_total; ni += N_batch){
        uint32_t N = min(N_total - ni, N_batch);
        const uint32_t forward_N = (square || cached) ? N : N * 2;
        uint3 * parts_a = reinterpret_cast<uint3 *>(workspace);
        uint3 * parts_b = reinterpret_cast<uint3 *>(workspace + (((size_t)N) << k) * 3);
        uint3 *tail = wrap ? parts_b + (cached_b
            ? cached_carry_bytes(N, k, L) / sizeof(uint3) : (size_t)N * K) : nullptr;
        if (wrap) compute_reverse_tail<F>(A, B, tail, N, L_a, L_b, stride_A, stride_B, wrap, tail_k, tables);
        // Match the forward and inverse tile boundaries. The last eight
        // inverse levels include CRT reconstruction and the first carry pass.
        const bool finish256 = tables.finish256 && k >= 16 && k <= 28;
        const int i0 = finish256 ? (k <= 20 ? 8 : k <= 23 ? 13 : 16) : backward_schedule_local_start(k);
        const uint3 *local_roots = tables.local_roots();
        const uint32_t mask = tables.local_mask();
        bool fused_product = false;
        bool fused_backward = false;

        for (int i = 0; i < k; ){
            int schedule_op = finish256 ? (i >= i0 ? FFT_SCHEDULE_LOCAL :
                (i == 0 && i0 == 13 ? FFT_SCHEDULE_RADIX32 : FFT_SCHEDULE_RADIX256))
                                        : forward_schedule_op(k, i, cached);
            if (schedule_op == FFT_SCHEDULE_LOCAL){
                int local_size = 1 << (k - i);
                if (local_size <= 2048 || cached || square) {
                    fused_product = true;
                    fused_backward = i0 >= i;
                    const int blocks = min((size_t)N << i, (size_t)65536);
                    const int levels = fused_backward ? k - i0 : 0;
                    // A null multiplier squares the transformed input in registers.
                    const uint3 *multiplier = broadcast ? broadcast_parts : cached_b;
                    if (local_size <= 1024) {
                        const int threads = min(local_size / 4, 256);
                        if (summand)
                            fft_local_product<F, 1024, true, true><<<blocks, threads>>>(
                                parts_a, multiplier, k, i, tables.roots_table_lv1, local_roots,
                                N, tables.inv2n_table + k, levels, cache_stride, mask, summand);
                        else if (cached || square)
                            fft_local_product<F, 1024, true><<<blocks, threads>>>(
                                parts_a, multiplier, k, i, tables.roots_table_lv1, local_roots,
                                N, tables.inv2n_table + k, levels, cache_stride, mask);
                        else
                            fft_local_product<F, 1024><<<blocks, threads>>>(
                                parts_a, parts_b, k, i, tables.roots_table_lv1, local_roots,
                                N, tables.inv2n_table + k, levels, 0, mask);
                    } else if (local_size <= 2048) {
                        if (summand)
                            fft_local_product<F, 2048, true, true><<<blocks, 512>>>(
                                parts_a, multiplier, k, i, tables.roots_table_lv1, local_roots,
                                N, tables.inv2n_table + k, levels, cache_stride, mask, summand);
                        else if (cached || square)
                            fft_local_product<F, 2048, true><<<blocks, 512>>>(
                                parts_a, multiplier, k, i, tables.roots_table_lv1, local_roots,
                                N, tables.inv2n_table + k, levels, cache_stride, mask);
                        else
                            fft_local_product<F, 2048><<<blocks, 512>>>(
                                parts_a, parts_b, k, i, tables.roots_table_lv1, local_roots,
                                N, tables.inv2n_table + k, levels, 0, mask);
                    } else {
                        if (summand)
                            fft_local_product<F, 4096, true, true><<<blocks, 512>>>(
                            parts_a, multiplier, k, i, tables.roots_table_lv1, local_roots,
                            N, tables.inv2n_table + k, levels, cache_stride, mask, summand);
                        else
                            fft_local_product<F, 4096, true><<<blocks, 512>>>(
                            parts_a, multiplier, k, i, tables.roots_table_lv1, local_roots,
                            N, tables.inv2n_table + k, levels, cache_stride, mask);
                    }
                    break;
                }
                int num_blocks = min((((size_t)forward_N) << i), (size_t)65536);
                if (k - i <= 10){
                    fft_level_forward_final<F, 1024><<<num_blocks, min(local_size >> 2, 256)>>>(
                        parts_a,
                        k, i, tables.roots_table_lv1, tables.local_roots(), forward_N, tables.local_mask());
                }else if (k - i == 11){
                    fft_level_forward_final<F, 2048><<<num_blocks, min(local_size >> 2, 256)>>>(
                        parts_a,
                        k, i, tables.roots_table_lv1, tables.local_roots(), forward_N, tables.local_mask());
                }else{
                    fft_level_forward_final<F, 4096><<<num_blocks, min(local_size >> 1, 512)>>>(
                        parts_a,
                        k, i, tables.roots_table_lv1, tables.local_roots(), forward_N, tables.local_mask());
                }
                break;
            }else{
                if (schedule_op == FFT_SCHEDULE_RADIX256){
                    int num_blocks = min(((size_t)N) << (k - 11), (size_t)65536);
                    if (i != 0){
                        fft_radix256<F, false><<<num_blocks, dim3(16, 32), 49152>>>(
                            parts_a, // parts_b must be adjacent to it
                            k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                            forward_N
                        );
                    }else{
                        fft_radix256<F, false, true><<<num_blocks, dim3(16, 32), 49152>>>(
                            parts_a, k, i, tables.roots_table_lv1, tables.roots_table_lv2, forward_N,
                            A, B, L_a, L_b, stride_A, stride_B, square || cached);
                    }
                    i += 8;
                }else if (schedule_op == FFT_SCHEDULE_RADIX32){
                    int num_blocks = min(((size_t)N) << (k - 9), (size_t)65536);
                    if (i != 0){
                        fft_level_forward_radix32<F><<<num_blocks, dim3(32, 8, 1)>>>(
                            parts_a, // parts_b must be adjacent to it
                            k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                            forward_N
                        );
                        
                    }else{
                        fft_level_forward_radix32_initial<F><<<num_blocks, dim3(32, 8, 1)>>>(
                            A, B,
                            parts_a,
                            k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                            forward_N, L_a, L_b, stride_A, stride_B, square || cached
                        );
                    }
                    i += 5;
                }else{
                    int num_blocks = min(((size_t)N) << (k - 9), (size_t)65536);
                    if (i != 0){
                        fft_level_forward_radix16<F><<<num_blocks, 64>>>(
                            parts_a,
                            k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                            forward_N
                        );
                    }else{
                        fft_level_forward_radix16_initial<F><<<num_blocks, 64>>>(
                            A, B,
                            parts_a,
                            k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                            forward_N, L_a, L_b, stride_A, stride_B, square || cached
                        );
                    }
                    i += 4;
                }
            }
        }

        // fuse divide by K into pointwise mul
        if (!fused_product){
            const int threads_per_block = 512;
            int num_blocks = min(((((size_t)N) << k) + threads_per_block - 1) / threads_per_block, (size_t)65536);
            if (cached_b)
                pointwise_mul<F><<<num_blocks, threads_per_block>>>(parts_a, cached_b, (size_t)N * K, tables.inv2n_table + k,k);
            else if (broadcast)
                pointwise_mul_broadcast<F><<<num_blocks, threads_per_block>>>(parts_a, broadcast_parts, (size_t)N * K, K, tables.inv2n_table + k,k);
            else
                pointwise_mul<F><<<num_blocks, threads_per_block>>>(parts_a, square ? parts_a : parts_b, ((size_t)N) << k, tables.inv2n_table + k,k);
        }
        
        if (!fused_backward){
            int num_blocks = min((((size_t)N) << (i0 + 1)), (size_t)65536);
            int local_size = 1 << (k - i0);
            if (local_size <= 1024){
                fft_level_backward_final<F, 1024><<<num_blocks, min(local_size >> 2, 256)>>>(
                    parts_a,
                    k, i0, tables.roots_table_lv1, tables.local_roots(), N, tables.local_mask());
            }else if (local_size == 2048){
                fft_level_backward_final<F, 2048><<<num_blocks, min(local_size >> 2, 256)>>>(
                    parts_a,
                    k, i0, tables.roots_table_lv1, tables.local_roots(), N, tables.local_mask());
            }else{
                fft_level_backward_final<F, 4096><<<num_blocks, min(local_size >> 1, 512)>>>(
                    parts_a,
                    k, i0, tables.roots_table_lv1, tables.local_roots(), N, tables.local_mask());
            }
        }

        for (int i = i0 - 1; i >= 0; ){
            if (finish256 && i == 7) {
                fft_radix256<F, true, false, false, false, true><<<min((size_t)65536, (size_t)N << (k-13)), dim3(32, 32), 98304>>>(
                    parts_a, k, i, tables.roots_table_lv1, tables.roots_table_lv2, N,
                    nullptr, nullptr, L, 0, stride_ret, 0, false, ret,
                    reinterpret_cast<uint32_t *>(parts_b), tail, tail_k, wrap);
                break;
            }
            int schedule_op = finish256 ? (i == 12 ? FFT_SCHEDULE_RADIX32 : FFT_SCHEDULE_RADIX256)
                                        : backward_schedule_op(k, i);
            if (schedule_op == FFT_SCHEDULE_RADIX256){
                const int threads_per_block = 16;
                int num_blocks = min(((((size_t)N) << (k - 8)) + threads_per_block - 1) / threads_per_block, (size_t)65536);
                fft_radix256<F, true><<<num_blocks, dim3(16, 32), 49152>>>(
                    parts_a,
                    k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                    N
                );
                i -= 8;
            }else if (schedule_op == FFT_SCHEDULE_RADIX32){
                const int threads_per_block = 32;
                int num_blocks = min(((((size_t)N) << (k - 5)) + threads_per_block - 1) / threads_per_block, (size_t)65536);
                fft_level_backward_radix32<F><<<num_blocks, dim3(32, 8, 1)>>>(
                    parts_a,
                    k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                    N
                );
                i -= 5;
            }else if (schedule_op == FFT_SCHEDULE_RADIX32_INITIAL){
                const int threads_per_block = 32;
                int num_blocks = min(((((size_t)N) << (k - 5)) + threads_per_block - 1) / threads_per_block, (size_t)65536);
                fft_level_backward_radix32_initial<F><<<num_blocks, dim3(32, 8, 1)>>>(
                    parts_a, k, ret, reinterpret_cast<uint32_t*>(parts_b),
                    tables.roots_table_lv2,
                    N, L, stride_ret, tail, tail_k, wrap
                );
                break;
            }else{
                const int threads_per_block = 64;
                int num_blocks = min(((((size_t)N) << (k - 4)) + threads_per_block - 1) / threads_per_block, (size_t)65536);
                if (schedule_op == FFT_SCHEDULE_RADIX16 ||
                    (schedule_op == FFT_SCHEDULE_RADIX16_INITIAL && K == 8192)){
                    fft_level_backward_radix16<F><<<num_blocks, threads_per_block>>>(
                        parts_a,
                        k, i, tables.roots_table_lv1, tables.roots_table_lv2,
                        N
                    );
                    i -= 4;
                }else{
                    fft_level_backward_radix16_initial<F><<<num_blocks, threads_per_block>>>(
                        parts_a, k, ret, reinterpret_cast<uint32_t*>(parts_b),
                        tables.roots_table_lv2,
                        N, L, stride_ret, tail, tail_k, wrap
                    );
                    break;
                }
            }
        }

        if (wrap) {
            size_t count=(size_t)N*((wrap+31u)&~31u);
            emit_unwrapped_tail<F><<<min((size_t)65535,(count+255)/256),256>>>(
                tail,tail_k,wrap,ret,reinterpret_cast<uint32_t*>(parts_b),N,k,L,stride_ret);
        }

        if (K == 8192){
            int threads_per_block = min(L>>1, (size_t)1024);
            int num_blocks = min(N, 65536);
            add3_single_block<F><<<num_blocks, dim3(32, (threads_per_block + 31) / 32, 1)>>>(parts_a, ret, N, k, L, stride_ret);
        }else{
            if (N >= 85){
                int threads_per_block = min(L>>1, (size_t)1024);
                int num_blocks = min(N, 65536);
                add2_single_block<<<num_blocks, dim3(32, (threads_per_block + 31) / 32, 1)>>>(
                    ret, reinterpret_cast<uint32_t *>(parts_b),
                    N, k, L, stride_ret
                );
            }else{
                const int block_size = 2048;
                int num_blocks_x = min((size_t)256, max((size_t)1, (L + block_size - 1) / block_size));
                int num_blocks_y = min(N, 65536 / num_blocks_x);
                add2_reduce_blocks<<<dim3(num_blocks_x, num_blocks_y, 1), dim3(32, 32, 1)>>>(
                    ret, reinterpret_cast<uint32_t *>(parts_b), reinterpret_cast<ushort2 *>(parts_a), N, k, L, stride_ret
                );
                add2_combine_blocks<<<min(N, 65536), dim3(32, 32, 1)>>>(
                    reinterpret_cast<ushort2 *>(parts_a), N, L
                );
                add2_apply_blocks<<<dim3(num_blocks_x, num_blocks_y, 1), dim3(32, 32, 1)>>>(
                    ret, reinterpret_cast<ushort2 *>(parts_a), N, k, L, stride_ret
                );
            }
        }

        if (summand) summand += (size_t)N * K;
        if (cached_b) cached_b += (size_t)N * cache_stride;
        A += ((size_t)N) * stride_A;
        B += ((size_t)N) * stride_B;
        ret += ((size_t)N) * stride_ret;
    }
}

void batch_mul_ntt(uint32_t *A, uint32_t *B, uint32_t *ret, uint32_t *workspace,
    NTTPrecomputedTables tables, uint32_t N, uint32_t La, uint32_t Lb,
    uint32_t sa, uint32_t sb, uint32_t sr) {
    if (use_crt(tables, (size_t)La + Lb))
        batch_mul_ntt_impl<CRT>(A, B, ret, workspace, tables.crt_tables(), N, La, Lb, sa, sb, sr);
    else
        batch_mul_ntt_impl<Wide>(A, B, ret, workspace, tables, N, La, Lb, sa, sb, sr);
}

size_t batch_mul_ntt_workspace_size(uint32_t N, uint32_t L_a, uint32_t L_b){
    size_t L = (size_t)L_a + (size_t)L_b;
    size_t K = 1;
    while (K < L){
        K <<= 1;
    }
    if (K <= 2048){
        return N > 1 && K >= 64 ? K * sizeof(uint3) : 0;
    }
    // Per-batch transforms and tail scratch, plus one persistent broadcast
    // transform for multiple rows (the size API does not receive strides).
    uint32_t N_batch = get_N_max(N, L_a, L_b);
    if (K == 4096){
        return N_batch * K * sizeof(uint3);
    }
    uint32_t wrap = cyclic_wrap(L, L_a, L_b);
    if (wrap) {
        size_t T=2;
        while(T<(size_t)wrap*2)T*=2;
        return (N_batch * (K + T*2) + (N > 1 ? K/2 : 0)) * sizeof(uint3);
    }
    return (N_batch * K * 2 + (N > 1 ? K : 0)) * sizeof(uint3);
}

// With bit-reversed output, the first K coefficients of a length-2K
// transform are its even frequencies, i.e. the length-K transform of a
// B row that fits in K limbs. Keep the larger row stride for both products.
static size_t shared_transform_size(uint32_t La, uint32_t Lc, uint32_t Lb) {
    auto effective = [](uint32_t a, uint32_t b) {
        size_t L = (size_t)a + b, K = 1;
        while (K < L) K *= 2;
        return cyclic_wrap(L, a, b) ? K / 2 : K;
    };
    const size_t ka = effective(La, Lb), kc = effective(Lc, Lb);
    const size_t K = max(ka, kc), shorter = min(ka, kc);
    if (shorter < 8192 || K > ((size_t)1 << 31) || K > 2 * shorter ||
        std::getenv("GPUPI_OLD_SHARED_PAIR")) return 0;
    return K;
}

static uint32_t shared_batch_size(uint32_t N, uint32_t La, uint32_t Lc, uint32_t Lb, size_t K) {
    size_t budget = 6000000;
    if (const char *value = std::getenv("GPUPI_PAIR_CACHE_COEFS"))
        budget = max((size_t)65536, min((size_t)64000000, (size_t)std::strtoull(value, nullptr, 10)));
    uint32_t nb = min(get_N_max(N, La, Lb), get_N_max(N, Lc, Lb));
    return min(nb, (uint32_t)max((size_t)1, budget / K));
}

size_t batch_mul_ntt_shared_b_workspace_size(uint32_t N, uint32_t La, uint32_t Lc, uint32_t Lb) {
    size_t K = shared_transform_size(La, Lc, Lb);
    if (!K) return 0;
    uint32_t nb = shared_batch_size(N, La, Lc, Lb, K);
    return max(cached_scratch_size(nb, La, Lb),
               cached_scratch_size(nb, Lc, Lb)) + (size_t)nb * K * sizeof(uint3);
}

template<class F>
static void shared_impl(NTTProduct a, NTTProduct c, uint32_t *B, uint32_t Lb,
    uint32_t sb, uint32_t N, uint32_t *workspace, NTTPrecomputedTables tables) {
    size_t K = shared_transform_size(a.length, c.length, Lb);
    uint32_t nb = shared_batch_size(N, a.length, c.length, Lb, K);
    size_t scratch_bytes = max(cached_scratch_size(nb, a.length, Lb),
                              cached_scratch_size(nb, c.length, Lb));
    uint3 *cache = reinterpret_cast<uint3 *>(reinterpret_cast<char *>(workspace) + scratch_bytes);
    int k = 0; while (((size_t)1 << k) < K) ++k;
    for (uint32_t offset = 0; offset < N; offset += nb) {
        uint32_t rows = min(nb, N - offset);
        uint32_t *b = B + (size_t)offset * sb;
        forward_broadcast<F>(b, Lb, cache, k, tables, rows, sb);
        for (NTTProduct x : {a, c})
            batch_mul_ntt_impl<F>(x.input + (size_t)offset * x.stride_input, b,
                x.output + (size_t)offset * x.stride_output, workspace, tables,
                rows, x.length, Lb, x.stride_input, sb, x.stride_output, cache, K);
    }
}

template<class F>
__global__ void spectrum_product(uint3 *a, const uint3 *b, size_t n) {
    for (size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         j < n; j += (size_t)blockDim.x * gridDim.x)
        a[j] = F::mul(a[j], b[j]);
}

static size_t merge_transform_size(uint32_t length) {
    size_t K = 1;
    while (K < length) K *= 2;
    return K;
}

static uint32_t merge_batch(uint32_t rows, size_t K) {
    constexpr size_t budget = 6000000;
    return min(rows, (uint32_t)max((size_t)1, budget / K));
}

size_t batch_ntt_merge_workspace(BatchMPArray po, BatchMPArray qo, BatchMPArray ro) {
    const size_t K = merge_transform_size(ro.length);
    if (K > (1u << 27) || K < 32768 || po.length < 8192 || qo.length < 8192 ||
        po.length > K || qo.length > K) return 0;
    const uint32_t nb = merge_batch(qo.batch_size, K);
    const int k = __builtin_ctzll(K);
    const size_t aux = max(cached_scratch_size(nb, po.length / 2, po.length / 2),
                           cached_scratch_size(nb, qo.length / 2, qo.length / 2));
    return 2 * nb * K * sizeof(uint3) +
           max(aux, nb * K * sizeof(uint3) + cached_carry_bytes(nb, k, ro.length));
}

template<class F>
static void merge_impl(BatchMPArray p, BatchMPArray q, BatchMPArray r,
    BatchMPArray shifted, BatchMPArray po, BatchMPArray qo, BatchMPArray ro,
    uint32_t *workspace, size_t bytes, NTTPrecomputedTables tables) {
    const size_t K = merge_transform_size(ro.length);
    const int k = __builtin_ctzll(K);
    const uint32_t nb = merge_batch(qo.batch_size, K);
    // Keep both spectra beyond the product and carry scratch. The cached
    // even-frequency prefix also serves a shorter P or Q product.
    auto *cache = reinterpret_cast<uint3 *>(reinterpret_cast<char *>(workspace) + bytes) - 2 * nb * K;
    auto *sum = cache + nb * K;
    for (uint32_t row = 0; row < qo.batch_size; row += nb) {
        const uint32_t count = min(nb, qo.batch_size - row);
        auto at = [row](BatchMPArray a) { return a.data + (size_t)row * a.stride; };
        auto *qe = q.data + (size_t)2 * row * q.stride;
        auto *pe = p.data + (size_t)2 * row * p.stride;
        auto *right_r = r.data + ((size_t)2 * row + 1) * r.stride;
        forward_broadcast<F>(qe + q.stride, q.length, cache, k, tables, count, 2 * q.stride);
        batch_mul_ntt_impl<F>(qe, qe + q.stride, at(qo), workspace, tables, count,
            q.length, q.length, 2 * q.stride, 2 * q.stride, qo.stride, cache, K);
        forward_broadcast<F>(at(shifted), shifted.length, sum, k, tables, count, shifted.stride);
        spectrum_product<F><<<min((size_t)65535, (count * K + 255) / 256), 256>>>(sum, cache, count * K);
        forward_broadcast<F>(pe, p.length, cache, k, tables, count, 2 * p.stride);
        const uint32_t pp = min(count, po.batch_size - row);
        if (pp) batch_mul_ntt_impl<F>(pe + p.stride, pe, at(po), workspace, tables, pp,
            p.length, p.length, 2 * p.stride, 2 * p.stride, po.stride, cache, K);
        batch_mul_ntt_impl<F>(right_r, pe, at(ro), workspace, tables, count,
            r.length, p.length, 2 * r.stride, 2 * p.stride, ro.stride, cache, K, sum, ro.length);
    }
}

void batch_mul_ntt_shared_b(NTTProduct a, NTTProduct c, uint32_t *B, uint32_t Lb,
    uint32_t sb, uint32_t N, uint32_t *workspace, NTTPrecomputedTables tables) {
    if (use_crt(tables, (size_t)max(a.length,c.length) + Lb))
        shared_impl<CRT>(a,c,B,Lb,sb,N,workspace,tables.crt_tables());
    else
        shared_impl<Wide>(a,c,B,Lb,sb,N,workspace,tables);
}

void batch_ntt_merge(BatchMPArray p, BatchMPArray q, BatchMPArray r,
    BatchMPArray shifted, BatchMPArray po, BatchMPArray qo, BatchMPArray ro,
    uint32_t *workspace, size_t bytes, NTTPrecomputedTables tables) {
    if (use_crt(tables, ro.length))
        merge_impl<CRT>(p,q,r,shifted,po,qo,ro,workspace,bytes,tables.crt_tables());
    else
        merge_impl<Wide>(p,q,r,shifted,po,qo,ro,workspace,bytes,tables);
}

void batch_mul_ntt_tile(uint32_t *x, uint32_t nx, uint32_t *y, uint32_t ny,
    uint32_t *out, uint32_t tile, bool first, uint32_t *workspace, NTTPrecomputedTables tables) {
    const int k = __builtin_ctz(tile) + 1;
    const size_t scratch = cached_scratch_size(1, tile, tile);
    auto *cache = reinterpret_cast<uint3 *>(reinterpret_cast<char *>(workspace) + scratch);
    if (first) forward_broadcast<Wide>(x, nx, cache, k, tables);
    batch_mul_ntt_impl<Wide>(y, x, out, workspace, tables, 1, ny, nx,
        ny, nx, nx + ny, cache, 2 * tile);
}
