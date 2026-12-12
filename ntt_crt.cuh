#pragma once

// Three primes with 2^26 | p-1. Their product exceeds 2^90. A length K
// convolution has at most K limb products per coefficient (also for a
// cyclic convolution, or two linear convolutions each of length <= K).
// Thus K <= 2^26 and 32-bit limbs suffice for exact CRT recovery.
struct CRT {
    static constexpr unsigned A = 469762049, B = 1811939329, C = 2013265921;

    template<unsigned P>
    static __device__ __forceinline__ unsigned sum(unsigned x, unsigned y) {
        return min(x + y, x + y - P);
    }
    template<unsigned P>
    static __device__ __forceinline__ unsigned diff(unsigned x, unsigned y) {
        return min(x - y, x - y + P);
    }
    // R = 2^32. P^-1 = 2-P mod R. Subtracting a multiple of P cancels
    // the low word, leaving a signed high word in (-P,P).
    template<unsigned P>
    static __device__ __forceinline__ unsigned mont(unsigned x, unsigned y) {
        unsigned r;
        asm volatile("{ .reg .u32 l,h,m; mul.lo.u32 l,%1,%2; mul.hi.u32 h,%1,%2;"
                     "mul.lo.u32 m,l,%3; mul.hi.u32 l,m,%4; sub.u32 %0,h,l; }"
                     : "=r"(r) : "r"(x), "r"(y), "r"(2u-P), "r"(P));
        return min(r, r + P);
    }
    static __device__ __forceinline__ uint3 add(uint3 x, uint3 y) {
        return make_uint3(sum<A>(x.x,y.x), sum<B>(x.y,y.y), sum<C>(x.z,y.z));
    }
    static __device__ __forceinline__ uint3 sub(uint3 x, uint3 y) {
        return make_uint3(diff<A>(x.x,y.x), diff<B>(x.y,y.y), diff<C>(x.z,y.z));
    }
    static __device__ __forceinline__ uint3 mul(uint3 x, uint3 y) {
        return make_uint3(mont<A>(x.x,y.x), mont<B>(x.y,y.y), mont<C>(x.z,y.z));
    }
    static __device__ __forceinline__ uint3 input(unsigned x) {
        return make_uint3(mont<A>(x,67108855), mont<B>(x,671088638), mont<C>(x,268435454));
    }
    static __device__ __forceinline__ uint3 one() {
        return make_uint3(67108855, 671088638, 268435454);
    }
    static __device__ __forceinline__ uint3 output(uint3 x) {
        // Garner reconstruction x0 + A*y + A*B*z. Constants are R/A
        // modulo B and C, and R/B modulo C, respectively.
        unsigned y = mont<B>(diff<B>(x.y,x.x), 1449551460);
        unsigned t = mont<C>(diff<C>(x.z,x.x), 1225466210);
        unsigned z = mont<C>(diff<C>(t,y), 671088619);
        constexpr uint64_t ab = (uint64_t)A * B;
        uint64_t lo = (uint64_t)A * y + x.x + (uint64_t)(unsigned)ab * z;
        uint64_t hi = (uint64_t)(ab >> 32) * z + (lo >> 32);
        return make_uint3((unsigned)lo, (unsigned)hi, hi >> 32);
    }
};

__global__ void init_crt_roots(uint3 *hi, uint3 *lo, uint3 *scale) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    // Primitive 2^26-th roots from generators 3,13,31, scaled by R.
    uint3 w = make_uint3(201306597, 767185034, 1139881320);
    uint3 v = CRT::one();
    unsigned exp = __brev(i) >> 6;
    for (int j = 0; j < 26; ++j) {
        if (exp & (1u << j)) v = CRT::mul(v,w);
        w = CRT::mul(w,w);
    }
    lo[i] = v;
    if (i < 1024) {
        w = make_uint3(201306597, 767185034, 1139881320);
        v = CRT::one();
        exp = __brev(i) >> 22;
        for (int j = 0; j < 10; ++j) {
            if (exp & (1u << j)) v = CRT::mul(v,w);
            w = CRT::mul(w,w);
        }
        hi[i] = v;
    }
    if (!i) {
        // Data is unscaled, so the pointwise Montgomery product loses
        // one factor of R. Multiply by R^2 / K to normalize before inverse.
        v = make_uint3(460175152, 959408210, 1172168163);
        for (int k = 0; k <= 26; ++k) {
            scale[k] = v;
            v.x = (v.x + (v.x & 1) * CRT::A) >> 1;
            v.y = (v.y + (v.y & 1) * CRT::B) >> 1;
            v.z = (v.z + (v.z & 1) * CRT::C) >> 1;
        }
    }
}
