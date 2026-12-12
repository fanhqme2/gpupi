#pragma once

#include <stdint.h>

constexpr uint32_t kRootTableBits = 21;

struct NTTPrecomputedTables{
    uint3 * roots_table_lv1; // size: 65536
    uint3 * roots_table_lv2; // size: 65536
    uint3 * inv2n_table; // size: 33
    uint3 *expanded = nullptr; // optional: 2^kRootTableBits entries
    // Optional second set of roots, packed in one allocation.
    static constexpr size_t crt_entries = 1024 + 65536 + 27 + (1u << kRootTableBits);
    uint3 *crt = nullptr;
    bool finish256 = false;
    NTTPrecomputedTables crt_tables() const {
        NTTPrecomputedTables t{};
        t.finish256 = finish256;
        t.roots_table_lv1 = crt;
        t.roots_table_lv2 = crt + 1024;
        t.inv2n_table = crt + 1024 + 65536;
        t.expanded = t.inv2n_table + 27;
        return t;
    }
    const uint3 *local_roots() const { return expanded ? expanded : roots_table_lv2; }
    uint32_t local_mask() const { return expanded ? (1u << kRootTableBits) - 1 : 65535; }
};

void init_ntt_precomputed_tables(NTTPrecomputedTables * tables);

// multiply N pairs of large integers using Number Theoretic Transform:
// A has L_a words with stride_A words per batch item.
// B has L_b words with stride_B words per batch item.
// output has L_a + L_b words with stride_ret words per batch item.
// A : N * stride_A, device memory pointer
// B : N * stride_B, device memory pointer
// ret : N * stride_ret, device memory pointer
// workspace : device memory pointer for temporary storage,
//             must be at least batch_mul_ntt_workspace_size(N, L_a, L_b) bytes
// we must have L_a <= stride_A, L_b <= stride_B, L_a + L_b <= stride_ret,
// Product length is supported through 2^31 limbs (tested with maximal limbs).
// The modulus p = 2^96 - 2^32 + 1 exceeds every exact coefficient:
// c_i <= min(L_a, L_b) * (2^32 - 1)^2 < 2^94 for L_a + L_b <= 2^31.
// For lengths through 2^26 the optional three-prime path also covers every
// coefficient. See ntt_crt.cuh for its bound.
void batch_mul_ntt(
    uint32_t * A,
    uint32_t * B,
    uint32_t * ret,
    uint32_t * workspace,
    NTTPrecomputedTables tables,
    uint32_t N,
    uint32_t L_a,
    uint32_t L_b,
    uint32_t stride_A,
    uint32_t stride_B,
    uint32_t stride_ret
);

// compute the workspace size needed for batch_mul_ntt
// returns the size in bytes
size_t batch_mul_ntt_workspace_size(uint32_t N, uint32_t L_a, uint32_t L_b);

struct NTTProduct {
    uint32_t *input, *output;
    uint32_t length, stride_input, stride_output;
};

// Returns zero when the shapes cannot share a transform efficiently.
size_t batch_mul_ntt_shared_b_workspace_size(uint32_t N, uint32_t La, uint32_t Lc, uint32_t Lb);
// Requires a nonzero shared workspace size and nonaliasing output arrays.
void batch_mul_ntt_shared_b(NTTProduct a, NTTProduct c, uint32_t *B, uint32_t Lb,
    uint32_t sb, uint32_t N, uint32_t *workspace, NTTPrecomputedTables tables);

struct BatchMPArray;
size_t batch_ntt_merge_workspace(BatchMPArray po, BatchMPArray qo, BatchMPArray ro);
void batch_ntt_merge(BatchMPArray p, BatchMPArray q, BatchMPArray r, BatchMPArray shifted,
    BatchMPArray po, BatchMPArray qo, BatchMPArray ro, uint32_t *workspace, size_t bytes,
    NTTPrecomputedTables tables);

// Reuse x's spectrum across consecutive full-size overlap-add products.
// The caller reserves the shared-pair workspace for two tile-sized inputs.
void batch_mul_ntt_tile(uint32_t *x, uint32_t nx, uint32_t *y, uint32_t ny,
    uint32_t *out, uint32_t tile, bool first, uint32_t *workspace, NTTPrecomputedTables tables);
