// Fused INT8 GEMM + requant for sm_90a: wgmma mainloop with q() applied to the
// int32 accumulators in registers, so only int8 activations ever reach HBM.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cute/tensor.hpp"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "tpow_device.cuh"

namespace tpow {

// Epilogue node: (acc, bias * Q_MUL) -> q(acc, bias). The caller pre-multiplies the bias, so
// ((c + b) * K) >> 24 becomes (c * K + bK) >> 24, exact modulo 2^32: one multiply-add per output.
// The fragment overload returns int8 directly, so the library's output conversion is the identity.
template <class T>
struct RequantOp {
    CUTLASS_HOST_DEVICE T operator()(T const& acc, T const& bias_k) const {
        return T(int8_t(uint8_t((uint32_t(acc) * Q_MUL + uint32_t(bias_k)) >> 24)));
    }
};

template <int N>
struct RequantOp<cutlass::Array<int32_t, N>> {
    using Frag = cutlass::Array<int32_t, N>;
    CUTLASS_HOST_DEVICE cutlass::Array<int8_t, N> operator()(Frag const& acc, Frag const& bias_k) const {
        cutlass::Array<int8_t, N> r;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i)
            r[i] = int8_t(uint8_t((uint32_t(acc[i]) * Q_MUL + uint32_t(bias_k[i])) >> 24));
        return r;
    }
};

// D[m][n] = q(sum_k A[m][k] * B[n][k], bias[m]) (bias passed pre-multiplied by Q_MUL) with A = W (out x in, row-major),
// B = X (rows x in, row-major) and D = next activations (rows x out, row-major).
template <int TileM, int TileN, int TileK,
          class EpiTile = cutlass::epilogue::collective::EpilogueTileAuto>
struct FusedGemm {
    using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
    using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecializedCooperative;
    using TileShape = cute::Shape<cute::Int<TileM>, cute::Int<TileN>, cute::Int<TileK>>;
    using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
    static constexpr auto kRound = cutlass::FloatRoundStyle::round_to_nearest;

    using Evt = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<RequantOp, int8_t, int32_t, kRound>,
        cutlass::epilogue::fusion::Sm90AccFetch,
        cutlass::epilogue::fusion::Sm90ColBroadcast<0, TileShape, int32_t, int32_t,
                                                    cute::Stride<cute::_1, cute::_0, cute::_0>>>;

    using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
        TileShape, ClusterShape,
        EpiTile,
        int32_t, int32_t,
        void, cutlass::layout::ColumnMajor, 16,
        int8_t, cutlass::layout::ColumnMajor, 16,
        EpilogueSchedule,
        Evt>::CollectiveOp;

    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
        int8_t, cutlass::layout::RowMajor, 16,
        int8_t, cutlass::layout::ColumnMajor, 16,
        int32_t,
        TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
        KernelSchedule>::CollectiveOp;

    using Kernel = cutlass::gemm::kernel::GemmUniversal<
        cute::Shape<int, int, int, int>, Mainloop, Epilogue, cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    Gemm op;

    // Binds fixed buffers once (untimed); run() then only launches the kernel.
    bool bind(const int8_t* w, const uint32_t* bias, const int8_t* x, int8_t* y,
              int out, int in, int rows, int sm_count) {
        using StrideA = typename Kernel::StrideA;
        using StrideB = typename Kernel::StrideB;
        using StrideD = typename Kernel::StrideD;
        cutlass::KernelHardwareInfo hw;
        hw.device_id = 0;
        hw.sm_count = sm_count;
        typename Gemm::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {out, rows, in, 1},
            {w, cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(out, in, 1)),
             x, cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(rows, in, 1))},
            {{}, nullptr, {}, y,
             cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(out, rows, 1))},
            hw};
        args.epilogue.thread = {{}, {reinterpret_cast<const int32_t*>(bias), 0, {}}, {}};
        // Walk M (rows of W) fastest so the CTAs running together share a few X strips and W stays in L2.
        using Raster = decltype(args.scheduler.raster_order);
        args.scheduler.raster_order = Raster::AlongM;
        if (op.can_implement(args) != cutlass::Status::kSuccess) return false;
        if (Gemm::get_workspace_size(args) != 0) return false;
        return op.initialize(args, nullptr) == cutlass::Status::kSuccess;
    }

    bool run(cudaStream_t stream) { return op.run(stream) == cutlass::Status::kSuccess; }
};

}  // namespace tpow
