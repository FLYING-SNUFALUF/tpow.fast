// TPoW-v1 GPU solver for H100 NVL (sm_90a).
//   * weights/biases/inputs: SHA-256 counter-mode PRG kernels
//   * embed + hidden layers: persistent warp-specialised wgmma INT8 GEMM with q()
//     fused into the epilogue (tpow_fused.cuh); int32 C never touches HBM
//   * head (32 outputs): cuBLASLt INT8 GEMM + requantisation kernel
//   * per-unit SHA-256 digest kernel, async D2H copy, host emits batch b-1
//     while the GPU computes batch b.
// Device-side asserts emit calls that serialise the wgmma pipeline; compile them out.
#ifndef NDEBUG
#define NDEBUG
#endif
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

#include "tpow_solver.h"
#include "tpow_device.cuh"
#include "tpow_fused.cuh"

#define CK(call)                                                                       \
    do {                                                                               \
        cudaError_t e_ = (call);                                                       \
        if (e_ != cudaSuccess) {                                                       \
            std::fprintf(stderr, "solver: %s:%d %s: %s\n", __FILE__, __LINE__, #call,  \
                         cudaGetErrorString(e_));                                      \
            return -1;                                                                 \
        }                                                                              \
    } while (0)

#define CKB(call)                                                                      \
    do {                                                                               \
        cublasStatus_t s_ = (call);                                                    \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                             \
            std::fprintf(stderr, "solver: %s:%d %s: cublas status %d\n", __FILE__,     \
                         __LINE__, #call, int(s_));                                    \
            return -1;                                                                 \
        }                                                                              \
    } while (0)

namespace {

using tpow::SeedWords;

// Units per GPU batch: 126,720 rows = 660 N-tiles of 192, so every layer is 16 x 660 tiles,
// a whole number (80) per SM for the persistent scheduler.
constexpr int kBatchUnits = 7920;
constexpr size_t kWorkspaceBytes = 64u << 20;
constexpr int kMaxAlgos = 32;

// ── kernels ──────────────────────────────────────────────────────────────────

// out[0 .. n_bytes) = PRG stream bytes starting at block `first_block`.
__global__ void prg_fill_kernel(SeedWords seed, uint32_t stream, uint64_t first_block,
                                uint64_t n_bytes, uint8_t* __restrict__ out) {
    uint64_t blk = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    uint64_t off = blk * 32;
    if (off >= n_bytes) return;
    uint32_t w[8];
    tpow::prg_block(seed, stream, first_block + blk, w);
    if (off + 32 <= n_bytes && (reinterpret_cast<uintptr_t>(out + off) & 15) == 0) {
        uint4 v0, v1;
        v0.x = tpow::bswap32(w[0]); v0.y = tpow::bswap32(w[1]); v0.z = tpow::bswap32(w[2]); v0.w = tpow::bswap32(w[3]);
        v1.x = tpow::bswap32(w[4]); v1.y = tpow::bswap32(w[5]); v1.z = tpow::bswap32(w[6]); v1.w = tpow::bswap32(w[7]);
        reinterpret_cast<uint4*>(out + off)[0] = v0;
        reinterpret_cast<uint4*>(out + off)[1] = v1;
    } else {
        for (int j = 0; j < 32 && off + j < n_bytes; ++j) out[off + j] = uint8_t(w[j >> 2] >> (24 - 8 * (j & 3)));
    }
}

// y[r][j] = q(c[r][j], bias[j]); 4 elements per thread (out % 4 == 0).
__global__ void requant_kernel(const int32_t* __restrict__ c, const uint32_t* __restrict__ bias,
                               int8_t* __restrict__ y, uint64_t n4, uint32_t out) {
    uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (i >= n4) return;
    int4 v = reinterpret_cast<const int4*>(c)[i];
    uint32_t j = uint32_t((i * 4) % out);
    char4 r;
    r.x = tpow::q(v.x, bias[j]);
    r.y = tpow::q(v.y, bias[j + 1]);
    r.z = tpow::q(v.z, bias[j + 2]);
    r.w = tpow::q(v.w, bias[j + 3]);
    reinterpret_cast<char4*>(y)[i] = r;
}

// b[j] *= Q_MUL (mod 2^32), once per seed, for the layers whose epilogue is fused.
__global__ void premul_bias_kernel(uint32_t* __restrict__ b, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] *= tpow::Q_MUL;
}

struct SeedBytes { uint8_t b[32]; };

// One thread per unit: digest over the unit's m*h head-output bytes.
__global__ void digest_kernel(SeedBytes seed, uint64_t first_unit, uint32_t n_units,
                              const int8_t* __restrict__ y, uint32_t unit_bytes,
                              uint8_t* __restrict__ out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_units) return;
    tpow::unit_digest(seed.b, first_unit + i, y + uint64_t(i) * unit_bytes, unit_bytes, out + 16ull * i);
}

// One thread per unit for the tpow-v1 shape (m * h == 512): the 560-byte message
// "tpow/v1D" || seed || le64(unit) || y is exactly 9 SHA-256 blocks, so y is read as aligned words.
__global__ void digest512_kernel(SeedWords sw, uint64_t first_unit, uint32_t n_units,
                                 const int8_t* __restrict__ y, uint8_t* __restrict__ out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_units) return;
    const uint64_t unit = first_unit + i;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(y) + size_t(i) * 128;
    uint32_t st[8], m[16];
    tpow::sha256_iv(st);
    m[0] = 0x74706f77u;  // "tpow"
    m[1] = 0x2f763144u;  // "/v1D"
    #pragma unroll
    for (int j = 0; j < 8; ++j) m[2 + j] = sw.w[j];
    m[10] = tpow::bswap32(uint32_t(unit));
    m[11] = tpow::bswap32(uint32_t(unit >> 32));
    #pragma unroll
    for (int j = 0; j < 4; ++j) m[12 + j] = tpow::bswap32(w[j]);
    tpow::sha256_compress(st, m);
    for (int b = 0; b < 7; ++b) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) m[j] = tpow::bswap32(w[4 + 16 * b + j]);
        tpow::sha256_compress(st, m);
    }
    #pragma unroll
    for (int j = 0; j < 12; ++j) m[j] = tpow::bswap32(w[116 + j]);
    m[12] = 0x80000000u;
    m[13] = 0;
    m[14] = 0;
    m[15] = 560u * 8u;
    tpow::sha256_compress(st, m);
    uint4 d;
    d.x = tpow::bswap32(st[0]); d.y = tpow::bswap32(st[1]); d.z = tpow::bswap32(st[2]); d.w = tpow::bswap32(st[3]);
    reinterpret_cast<uint4*>(out)[i] = d;
}

// ── solver state ─────────────────────────────────────────────────────────────

struct LayerDev {
    int out = 0, in = 0;
    int8_t* w = nullptr;
    uint32_t* b = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    std::vector<cublasLtMatmulAlgo_t> cand;  // heuristic candidates, timed once in tpow_init
    bool fused = false;
};

// 256x192 CTA tiles (two consumer warpgroups, two 64x192 wgmma atoms each). Hidden layers
// use a K tile of 128; the embed layer has K = 64, so it gets a K = 64 tile.
// Both epilogues stage and TMA-store each CTA tile as two 128x192 sub-tiles.
using EpiTile = cute::Shape<cute::_128, cute::Int<192>>;
using HiddenGemm = tpow::FusedGemm<256, 192, 128, EpiTile>;
using EmbedGemm = tpow::FusedGemm<256, 192, 64, EpiTile>;

struct State {
    tpow_params_t p{};
    int rows = 0;  // rows per batch
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* workspace = nullptr;
    std::vector<LayerDev> layers;
    std::vector<HiddenGemm> fused;
    std::vector<EmbedGemm> fused64;
    int8_t* x0 = nullptr;
    int8_t* act[2] = {nullptr, nullptr};
    int32_t* c = nullptr;
    uint8_t* dig = nullptr;
    uint8_t* hdig[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
} S;

int setup_layer_gemm(LayerDev& L, int rows) {
    tpow::GemmArgs g = tpow::layer_gemm_args(L.out, L.in, rows);
    CKB(cublasLtMatmulDescCreate(&L.op, CUBLAS_COMPUTE_32I, CUDA_R_32I));
    cublasOperation_t ta = g.transa ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t tb = g.transb ? CUBLAS_OP_T : CUBLAS_OP_N;
    CKB(cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CKB(cublasLtMatmulDescSetAttribute(L.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    // Stored (pre-op) shapes, column-major: A is k x m (opA = T), B is k x n, C is m x n.
    CKB(cublasLtMatrixLayoutCreate(&L.la, CUDA_R_8I, g.k, g.m, g.lda));
    CKB(cublasLtMatrixLayoutCreate(&L.lb, CUDA_R_8I, g.k, g.n, g.ldb));
    CKB(cublasLtMatrixLayoutCreate(&L.lc, CUDA_R_32I, g.m, g.n, g.ldc));
    cublasLtMatmulPreference_t pref;
    CKB(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws = kWorkspaceBytes;
    CKB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    cublasLtMatmulHeuristicResult_t res[kMaxAlgos];
    int found = 0;
    CKB(cublasLtMatmulAlgoGetHeuristic(S.lt, L.op, L.la, L.lb, L.lc, L.lc, pref, kMaxAlgos, res, &found));
    cublasLtMatmulPreferenceDestroy(pref);
    if (found == 0) {
        std::fprintf(stderr, "solver: no cuBLASLt int8 algorithm for m=%d n=%d k=%d\n", g.m, g.n, g.k);
        return -1;
    }
    L.algo = res[0].algo;
    for (int i = 0; i < found; ++i)
        if (res[i].state == CUBLAS_STATUS_SUCCESS) L.cand.push_back(res[i].algo);
    return 0;
}

// Untimed (init only): run every candidate algorithm on the bound buffers and keep the fastest.
// All candidates compute the same exact int32 product, so the choice cannot change the output.
int tune_layer_gemm(LayerDev& L, const int8_t* x) {
    const int32_t alpha = 1, beta = 0;
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    float best = 0.0f;
    bool have = false;
    for (const cublasLtMatmulAlgo_t& a : L.cand) {
        bool ok = true;
        for (int it = 0; it < 4 && ok; ++it) {  // first pass warms up, three are timed
            if (it == 1) CK(cudaEventRecord(t0, S.stream));
            ok = cublasLtMatmul(S.lt, L.op, &alpha, L.w, L.la, x, L.lb, &beta, S.c, L.lc, S.c, L.lc, &a,
                                S.workspace, kWorkspaceBytes, S.stream) == CUBLAS_STATUS_SUCCESS;
        }
        if (!ok) continue;
        CK(cudaEventRecord(t1, S.stream));
        CK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        if (!have || ms < best) { best = ms; L.algo = a; have = true; }
    }
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return 0;
}

int gemm(const LayerDev& L, const int8_t* x) {
    const int32_t alpha = 1, beta = 0;  // int32 scale type: exact
    CKB(cublasLtMatmul(S.lt, L.op, &alpha, L.w, L.la, x, L.lb, &beta, S.c, L.lc, S.c, L.lc, &L.algo,
                       S.workspace, kWorkspaceBytes, S.stream));
    return 0;
}

int prg_fill(const SeedWords& sw, uint32_t stream, uint64_t first_block, uint64_t n_bytes, void* out) {
    uint64_t blocks = (n_bytes + 31) / 32;
    unsigned grid = unsigned((blocks + 255) / 256);
    prg_fill_kernel<<<grid, 256, 0, S.stream>>>(sw, stream, first_block, n_bytes, static_cast<uint8_t*>(out));
    CK(cudaGetLastError());
    return 0;
}

// Full pipeline for one batch of kBatchUnits units starting at `first_unit`.
int compute_batch(const SeedWords& sw, const SeedBytes& sb, uint64_t first_unit) {
    const tpow_params_t& p = S.p;
    const uint64_t first_row = first_unit * p.m;
    if (prg_fill(sw, tpow::STREAM_X, first_row * (p.e / 32), uint64_t(S.rows) * p.e, S.x0)) return -1;
    const int8_t* in = S.x0;
    int cur = 0;
    for (size_t l = 0; l < S.layers.size(); ++l) {
        const LayerDev& L = S.layers[l];
        if (L.fused) {
            // Buffers were bound at init: layer l reads x0 / act[(l-1)&1], writes act[l&1].
            if (!(L.in % 128 ? S.fused64[l].run(S.stream) : S.fused[l].run(S.stream))) return -1;
        } else {
            if (gemm(L, in)) return -1;
            uint64_t n4 = uint64_t(S.rows) * L.out / 4;
            requant_kernel<<<unsigned((n4 + 255) / 256), 256, 0, S.stream>>>(S.c, L.b, S.act[cur], n4, L.out);
            CK(cudaGetLastError());
        }
        in = S.act[cur];
        cur ^= 1;
    }
    // `in` now holds rows x h head outputs, unit-major (m consecutive rows per unit).
    if (p.m * p.h == 512) {
        digest512_kernel<<<(kBatchUnits + 127) / 128, 128, 0, S.stream>>>(sw, first_unit, kBatchUnits, in, S.dig);
    } else {
        digest_kernel<<<(kBatchUnits + 127) / 128, 128, 0, S.stream>>>(sb, first_unit, kBatchUnits, in, p.m * p.h, S.dig);
    }
    CK(cudaGetLastError());
    return 0;
}

// Biases of layer l. Fused layers store b * Q_MUL: (c + b) * K == c * K + b * K mod 2^32, so the
// epilogue needs one multiply-add per output instead of an add and a multiply.
int fill_bias(const SeedWords& sw, uint32_t l, const LayerDev& L) {
    if (prg_fill(sw, tpow::stream_b(l), 0, uint64_t(L.out) * 4, L.b)) return -1;
    if (L.fused) {
        premul_bias_kernel<<<unsigned((L.out + 255) / 256), 256, 0, S.stream>>>(L.b, uint32_t(L.out));
        CK(cudaGetLastError());
    }
    return 0;
}

}  // namespace

extern "C" int tpow_init(const tpow_params_t* params) {
    S.p = *params;
    const tpow_params_t& p = S.p;
    if (p.e % 32 || p.d % 64 || p.h % 16) return -1;
    S.rows = kBatchUnits * int(p.m);
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);  // the host thread sleeps while it waits
    CK(cudaSetDevice(0));
    CK(cudaStreamCreateWithFlags(&S.stream, cudaStreamNonBlocking));
    CKB(cublasLtCreate(&S.lt));
    CK(cudaMalloc(&S.workspace, kWorkspaceBytes));
    const int nl = int(p.hidden_layers) + 2;
    S.layers.resize(nl);
    S.fused.resize(nl);
    S.fused64.resize(nl);
    int sm_count = 0;
    CK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaMalloc(&S.x0, size_t(S.rows) * p.e));
    CK(cudaMalloc(&S.act[0], size_t(S.rows) * p.d));
    CK(cudaMalloc(&S.act[1], size_t(S.rows) * p.d));
    for (int l = 0; l < nl; ++l) {
        LayerDev& L = S.layers[l];
        L.out = l == 0 ? int(p.d) : (l <= int(p.hidden_layers) ? int(p.d) : int(p.h));
        L.in = l == 0 ? int(p.e) : int(p.d);
        CK(cudaMalloc(&L.w, size_t(L.out) * L.in));
        CK(cudaMalloc(&L.b, size_t(L.out) * 4));
        // Wide outputs with a K that fills whole tiles take the fused path; the narrow head stays on cuBLASLt.
        L.fused = L.out >= 128 && L.in % 64 == 0;
        if (L.fused) {
            const int8_t* x = l == 0 ? S.x0 : S.act[(l - 1) & 1];
            bool ok = L.in % 128 ? S.fused64[l].bind(L.w, L.b, x, S.act[l & 1], L.out, L.in, S.rows, sm_count)
                                 : S.fused[l].bind(L.w, L.b, x, S.act[l & 1], L.out, L.in, S.rows, sm_count);
            if (!ok) return -1;
        } else if (setup_layer_gemm(L, S.rows)) {
            return -1;
        }
    }
    int c_out = 0;  // widest layer still using the int32 C buffer
    for (const LayerDev& L : S.layers) if (!L.fused && L.out > c_out) c_out = L.out;
    if (c_out) CK(cudaMalloc(&S.c, size_t(S.rows) * c_out * 4));
    CK(cudaMalloc(&S.dig, size_t(kBatchUnits) * 16));
    for (int i = 0; i < 2; ++i) {
        CK(cudaMallocHost(&S.hdig[i], size_t(kBatchUnits) * 16));
        CK(cudaEventCreateWithFlags(&S.done[i], cudaEventDisableTiming | cudaEventBlockingSync));
    }
    // Untimed warm-up with an arbitrary seed: loads kernels, primes cuBLASLt.
    uint8_t warm[32] = {0};
    SeedWords sw = tpow::seed_words(warm);
    SeedBytes sb;
    std::memcpy(sb.b, warm, 32);
    for (int l = 0; l < nl; ++l) {
        LayerDev& L = S.layers[l];
        if (prg_fill(sw, tpow::stream_w(l), 0, uint64_t(L.out) * L.in, L.w)) return -1;
        if (fill_bias(sw, uint32_t(l), L)) return -1;
    }
    if (compute_batch(sw, sb, 0)) return -1;
    CK(cudaStreamSynchronize(S.stream));
    // The warm-up left real activations in the buffers: time the cuBLASLt candidates on them.
    for (int l = 0; l < nl; ++l) {
        if (S.layers[l].fused) continue;
        if (tune_layer_gemm(S.layers[l], l == 0 ? S.x0 : S.act[(l - 1) & 1])) return -1;
    }
    if (compute_batch(sw, sb, 0)) return -1;
    CK(cudaStreamSynchronize(S.stream));
    return 0;
}

extern "C" int tpow_run(const uint8_t seed[32], uint64_t first_unit, uint64_t n_units,
                        tpow_emit_fn emit, void* emit_ctx) {
    SeedWords sw = tpow::seed_words(seed);
    SeedBytes sb;
    std::memcpy(sb.b, seed, 32);
    // Seed-dependent weights and biases (inside the timed window).
    for (size_t l = 0; l < S.layers.size(); ++l) {
        LayerDev& L = S.layers[l];
        if (prg_fill(sw, tpow::stream_w(uint32_t(l)), 0, uint64_t(L.out) * L.in, L.w)) return -1;
        if (fill_bias(sw, uint32_t(l), L)) return -1;
    }
    const uint64_t n_batches = (n_units + kBatchUnits - 1) / kBatchUnits;
    for (uint64_t b = 0; b <= n_batches; ++b) {
        if (b < n_batches) {
            // Full batches only; units beyond n are computed and discarded.
            if (compute_batch(sw, sb, first_unit + b * kBatchUnits)) return -1;
            CK(cudaMemcpyAsync(S.hdig[b & 1], S.dig, size_t(kBatchUnits) * 16, cudaMemcpyDeviceToHost, S.stream));
            CK(cudaEventRecord(S.done[b & 1], S.stream));
        }
        if (b > 0) {
            // Emit the previous batch while the GPU works on this one.
            const uint64_t pb = b - 1;
            CK(cudaEventSynchronize(S.done[pb & 1]));
            uint64_t k = n_units - pb * kBatchUnits;
            if (k > kBatchUnits) k = kBatchUnits;
            if (emit(emit_ctx, S.hdig[pb & 1], k) != 0) return -1;
        }
    }
    return 0;
}
