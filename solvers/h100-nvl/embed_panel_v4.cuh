// Two 64-row consumers per CTA. A third warpgroup expands X during the previous tile.
// Double-buffer the K=64 input rows. The output uses the same permutation
// and SW128 vector addresses as the hidden layers. ACC_OFFSET must match
// the input-layer bias adjustment in the solver (currently zero).
#pragma once

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cute/arch/mma_sm90_gmma.hpp>

#include <cstdint>
#include <cstdio>
#include <utility>
#include "schedule.cuh"

namespace tpow_embed_v4 {
// A fixed input descriptor keeps captured launch arguments valid for every batch.
struct EmbedInput {
    tpow::PrgMidstate mid;
    uint64_t first;
    uint32_t blocks;
};
__global__ void init_input(EmbedInput* out, tpow::PrgMidstate mid, uint64_t first, uint32_t blocks) {
    *out = {mid, first, blocks};
}

constexpr uint32_t kQMul             = 0x9E3779B1u;
constexpr uint32_t kDefaultAccOffset = 0x00555555u;

namespace detail {

inline int make_tmap_sw64(CUtensorMap* out_tmap, const void* ptr,
                          uint64_t dim0_k, uint64_t dim1_rows,
                          uint32_t box0, uint32_t box1,
                          CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    cudaError_t err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status);
    if (err != cudaSuccess || !fn || status != cudaDriverEntryPointSuccess) {
        std::fprintf(stderr, "embed_panel_v4: cuTensorMapEncodeTiled v12000 unavailable (%s)\n",
                     cudaGetErrorString(err));
        return -1;
    }
    auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
    cuuint64_t gdim[2] = {dim0_k, dim1_rows};
    cuuint64_t gstr[1] = {dim0_k};
    cuuint32_t bdim[2] = {box0, box1};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = encode(
        out_tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
        l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "embed_panel_v4: cuTensorMapEncodeTiled failed (%d)\n", int(r));
        return -1;
    }
    return 0;
}

__device__ __forceinline__ void wait_parity(uint32_t bar, uint32_t parity) {
    tpow_schedule::wait_stage(bar, parity);
}
__device__ __forceinline__ void tma_load_cta(
    uint32_t dst, const CUtensorMap* map, int32_t c0, int32_t c1, uint32_t bar, uint64_t hint) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(hint) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t smem_addr) {
    return (2ull << 62) | (32ull << 32) | (1ull << 16) | (uint64_t(smem_addr) >> 4);
}

template <size_t... I>
__device__ __forceinline__ void mma_64x256x32(uint64_t a, uint64_t b, uint32_t* c, bool add, std::index_sequence<I...>) {
#if defined(CUTE_ARCH_MMA_SM90A_ENABLED)
    using namespace cute::SM90::GMMA;
    auto scale = add ? ScaleOut::One : ScaleOut::Zero;
#if TPOW_USE_SAT
    MMA_64x256x32_S32S8S8_SS_TN_SATURATE::fma(a, b, c[I]..., scale);
#else
    MMA_64x256x32_S32S8S8_SS_TN::fma(a, b, c[I]..., scale);
#endif
#else
    (void)a; (void)b; (void)c; (void)add;
#endif
}

__device__ __forceinline__ uint32_t pack_top(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return __byte_perm(__byte_perm(a, b, 0x7373), __byte_perm(c, d, 0x7373), 0x5410);
}

} // namespace detail

template <int CN = 2>
constexpr int embed_panel_v4_smem_bytes() {
    return 2 * 128 * 64 + (16 / CN) * 256 * 64 + 256 + (16 / CN) * 1024;
}

// Keep eight W0 panels in each CTA. Stage X0 in two 8192-byte slots.
template <int CN = 2, uint32_t ACC_OFFSET = kDefaultAccOffset>
__global__ void __launch_bounds__(384, 1) __cluster_dims__(2, 1, 1)
embed_panel_v4_kernel(
    const EmbedInput* __restrict__ input,
    const __grid_constant__ CUtensorMap tmap_w0,
    const uint32_t* __restrict__ b0_adj,
    int8_t* __restrict__ y_panel,
    int M_rows,
    int M_tiles,
    int x0_row_base)
{
    using namespace detail;
    static_assert(CN == 2);
    constexpr int BM = 128, BN = 256, NC = 16 / CN;
    constexpr uint32_t A = BM * 64, B = BN * 64;
    constexpr uint32_t BAR = 2 * A + NC * B, BIAS_OFF = BAR + 256;
    static_assert(BIAS_OFF + NC * 1024 == embed_panel_v4_smem_bytes<CN>());
    const int first = blockIdx.x / CN, col = blockIdx.x % CN;
    const int stride = gridDim.x / CN;
    if (first >= M_tiles) return;
    extern __shared__ __align__(1024) uint8_t smem[];
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const uint32_t full = base + BAR, weights = full + 16;
    const int tid = threadIdx.x, wg = tid / 128, warp_in_wg = tid / 32 % 4;
    const int gid = tid % 32 / 4, t = tid % 4;
    auto* cached = reinterpret_cast<uint32_t*>(smem + BIAS_OFF);
    for (int j = tid; j < NC * BN; j += 384) {
        cached[j] = b0_adj[(j / BN * CN + col) * BN + ((j & 240) | ((j & 12) >> 1) | ((j & 2) << 2) | (j & 1))];
    }
    if (tid == 0) {
        #pragma unroll
        for (int j = 0; j < 3; ++j)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(full + j * 8) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(weights), "r"(NC * B) : "memory");
        #pragma unroll
        for (int p = 0; p < NC; ++p)
            tma_load_cta(base + 2 * A + p * B, &tmap_w0, 0, (p * CN + col) * BN, weights, 0x14F0000000000000ULL);
    }
    // Both remote shared arrays must exist before either warpgroup writes.
    asm volatile("barrier.cluster.arrive; barrier.cluster.wait;" ::: "memory");
    // Step -1 generates the first slot while the weight panels arrive.
    for (int mt = first - stride, step = -1; mt < M_tiles; mt += stride, ++step) {
        const unsigned slot = unsigned(step) & 1u;
        if (wg == 2) {
            if (mt + stride < M_tiles) {
                // Each of the two CTAs produces one half and delivers it
                // to both consumers. The leader is independent of the current WGMMA.
                const unsigned q = unsigned(tid - 256) + unsigned(col) * 128u;
                const unsigned local = unsigned(x0_row_base + (mt + stride) * BM) * 2u + q;
                uint32_t w[8]{};
                if (local < input->blocks) {
                    tpow::prg_block_mid(input->mid, input->first + local, w);
                    #pragma unroll
                    for (auto& word : w) word = tpow::bswap32(word);
                }
                const unsigned off = q * 32u;
                const unsigned dst = (slot ^ 1u) * A + (off ^ ((off >> 3) & 48u));
                *reinterpret_cast<uint4*>(smem + dst) = make_uint4(w[0], w[1], w[2], w[3]);
                *reinterpret_cast<uint4*>(smem + (dst ^ 16u)) = make_uint4(w[4], w[5], w[6], w[7]);
                uint32_t remote;
                asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(base + dst), "r"(col ^ 1));
                asm volatile("st.shared::cluster.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "r"(remote), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
                asm volatile("st.shared::cluster.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "r"(remote ^ 16u), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            }
        } else if (step < 0) {
            wait_parity(weights, 0);
        } else {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        uint64_t da = desc_sw64(base + slot * A + wg * 4096);
        #pragma unroll 1
        for (int p = 0; p < NC; ++p) {
            uint64_t db = desc_sw64(base + 2 * A + p * B);
            int nt = p * CN + col;
            uint32_t c[128]{};
            if constexpr (ACC_OFFSET != 0u) {
                #pragma unroll
                for (auto& v : c) v = ACC_OFFSET;
            }
            #pragma unroll
            for (auto& v : c) cute::warpgroup_fence_operand(v);
            cute::warpgroup_arrive();
            mma_64x256x32(da + 0, db + 0, c, ACC_OFFSET != 0u, std::make_index_sequence<128>{});
            mma_64x256x32(da + 2, db + 2, c, true,             std::make_index_sequence<128>{});
            cute::warpgroup_commit_batch();
            cute::warpgroup_wait<0>();
            #pragma unroll
            for (auto& v : c) cute::warpgroup_fence_operand(v);

            const int r0 = mt * BM + wg * 64 + warp_in_wg * 16 + gid;
            const uint32_t* b_tile = reinterpret_cast<const uint32_t*>(smem + BIAS_OFF) + (nt / CN) * 256;

            // Keep the public parent's adjacent 128-channel panels within each strip.
            int8_t* p0_r0 = y_panel + tpow_schedule::act_offset(nt * 2, r0);
            int8_t* p1_r0 = p0_r0 + tpow_schedule::kActStride;

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint2 bp[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint4 z = reinterpret_cast<const uint4*>(b_tile + g * 64)[j * 4 + t];
                    bp[2*j] = make_uint2(z.x, z.y);
                    bp[2*j+1] = make_uint2(z.z, z.w);
                }
                int8_t* base_r0 = (g < 2 ? p0_r0 : p1_r0) + ((((g & 1) * 4 + t) ^ (r0 & 7)) * 16);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint32_t p[16];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int a = g * 32 + j * 4 + i * 2;
                        p[j * 2]     = c[a]     * kQMul + bp[j].x;
                        p[j * 2 + 1] = c[a + 1] * kQMul + bp[j].y;
                    }
                    uint32_t o0 = pack_top(p[0],  p[1],  p[2],  p[3]);
                    uint32_t o1 = pack_top(p[4],  p[5],  p[6],  p[7]);
                    uint32_t o2 = pack_top(p[8],  p[9],  p[10], p[11]);
                    uint32_t o3 = pack_top(p[12], p[13], p[14], p[15]);
                    {
                        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                     :: "l"(base_r0 + i * 1024), "r"(o0), "r"(o1), "r"(o2), "r"(o3) : "memory");
                    }
                }
            }
        }
        }
        // Consumers finish the old slot and the producer publishes the other.
        asm volatile("barrier.cluster.arrive; barrier.cluster.wait;" ::: "memory");
    }
}

template <int CN = 2, uint32_t ACC_OFFSET = kDefaultAccOffset>
struct CachedEmbedPanelV4Op {
    static constexpr int kSmemBytes = embed_panel_v4_smem_bytes<CN>();

    const EmbedInput* input = nullptr;
    CUtensorMap tmap_w0{};
    const uint32_t* b0_adj = nullptr;
    int8_t* y_panel = nullptr;
    int M_rows = 0;
    int n_pairs = 0;

    // The X0 descriptor covers all kBundle slices.
    int init(int M_rows_per_grid, int total_x0_rows,
             const int8_t* x0_ptr, const int8_t* w0_ptr,
             const uint32_t* b0_adj_ptr, int8_t* y_panel_ptr, int sm_count) {
        M_rows = M_rows_per_grid;
        b0_adj = b0_adj_ptr;
        y_panel = y_panel_ptr;
        input = reinterpret_cast<const EmbedInput*>(x0_ptr);
        if (detail::make_tmap_sw64(&tmap_w0, w0_ptr, 64, 4096,                    64, 256) != 0) return -1;

        auto kern = embed_panel_v4_kernel<CN, ACC_OFFSET>;
        if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != cudaSuccess) {
            return -1;
        }
        n_pairs = sm_count / CN;
        return (n_pairs > 0) ? 0 : -1;
    }

    int run(cudaStream_t stream, int x0_row_base = 0, int active_rows = -1) const {
        const int mr = (active_rows > 0) ? active_rows : M_rows;
        if (mr % 128) return -1;
        const int mt = mr / 128;
        embed_panel_v4_kernel<CN, ACC_OFFSET>
            <<<dim3(unsigned(n_pairs * CN), 1u, 1u), 384, kSmemBytes, stream>>>(
                input, tmap_w0, b0_adj, y_panel, mr, mt, x0_row_base);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
    }
};

} // namespace tpow_embed_v4
