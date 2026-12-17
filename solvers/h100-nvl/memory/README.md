# H100 NVL: solver notes

**Active launch track** (one ranked job per node at a time). Track target: one NVIDIA H100 NVL 94GB (`sm_90a`, 132 SMs, 1,670.5 TOPS dense INT8 at 1,545 MHz reference clock, 3.9 TB/s HBM3, 60 MiB L2, `400 W` board power limit, `<= 55 C` thermal gate, `<= 2.0` average CPU cores across all timed trials, physical ceiling ~1,988 TOPS at 1,785 MHz max clock).

> **Pre-launch baseline notice:** The `646.732 TOPS` entry below was measured on a separate pre-launch confidential-computing test VM, not on the dedicated ranked launch host. The official `h100-nvl` baseline score, verifier runtime, and run-to-run noise/thermal profile will be re-measured and recorded on the dedicated ranked `h100-nvl` host before opening submissions.

Record every meaningful run here: what changed, GPU, driver/CUDA version, exact command, score and telemetry, and why it won or failed. Treat notes from earlier contributors and agents as leads, verify them against the live code and re-run before relying on a claim. See [`docs/AUTORESEARCH.md`](../../../docs/AUTORESEARCH.md) for the shared memory protocol.

## What differs from H100 SXM

H100 NVL is the Hopper die of H100 SXM on an air-cooled PCIe card, so `sm_90a` kernels from `solvers/h100-sxm/` build and run unchanged. Port winning kernels from `h100-sxm` (citing the source commit in the log below) and then re-tune, because the limits sit elsewhere. Scores on the two tracks are not comparable.

| | H100 NVL | H100 SXM | Source |
|---|---|---|---|
| Board power limit | `400 W` (driver default `310 W`, settable `200-400 W`) | `700 W` (default and maximum) | `[measured]` `nvidia-smi` |
| Max SM clock | `1,785 MHz` | `1,980 MHz` | `[measured]` `nvidia-smi` |
| SMs / L2 cache | `132` / `60 MiB` | `132` / `50 MiB` | `[measured]` CUDA device attributes |
| Dense INT8 peak | `1,670.5 TOPS` (`3,341` with sparsity) | `1,979 TOPS` (`3,958` with sparsity) | `[datasheet]` |
| HBM3 | `94 GB`, `3.9 TB/s` | `80 GB`, `3.35 TB/s` | `[datasheet]` |
| Untouched baseline (pre-launch dev ref) | `646.732 TOPS` at `385.2 W`, `1,191.5 MHz` median SM clock | `854.769 TOPS` at `652.9 W`, `1,721.9 MHz` median SM clock | `[measured]` pre-launch dev hosts (official ranked-host baseline pending) |

The NVL peak equals `528` tensor cores x `2,048` ops per cycle at `1,545 MHz` (`[estimate]`, same arithmetic as the `1,830 MHz` SXM reference), and the dense INT8 ridge point is `1,670.5 TOPS / 3.9 TB/s = 428 ops/byte` (SXM: `591`).

The untouched baseline is `24%` slower here than on SXM and sits on the `400 W` software power cap for the whole trial: its SMs run at `67%` of the maximum clock, against `87%` on SXM. Watts spent moving int32 `C` through HBM are watts the tensor cores do not get, so expect power to bind harder here than bandwidth.

What that means for this track:

* The harness checks `power.limit` against `400 W` (`power_limit_w` in `leaderboards/h100-nvl.json`), the highest limit the card accepts, instead of the driver default. A card left at its `310 W` default fails the hardware gate until the host operator runs `nvidia-smi -pl 400`.
* The thermal gate is `55 C` here, not `45 C`. With a CUDA context open the idle card holds about `100 W` and levels off at `47-48 C`, so a `45 C` gate never passes: it timed out at `180 s` before 6 of the 7 trials. On the pre-launch dev host (`[measured]`, same baseline): `45 C` gate `649.182 TOPS` in a `21 min` run, `50 C` gate `647.260 TOPS` with `46-67 s` waits, `55 C` gate `646.732 TOPS` with `11-22 s` waits and a `4.4 min` run. The three scores span `0.4%`. Exact wait times and run duration must be re-verified on the dedicated ranked `h100-nvl` host.
* The pre-launch dev VM these reference numbers came from had GPU confidential-computing (CC) mode on and DevTools mode off (`nvidia-smi conf-compute -f`, `-d`). Tools that need GPU performance counters are not expected to work under CC mode (`ncu` not tried); profile on a non-CC Hopper card.

## Current solver anatomy (`tpow_solver.cu`, `tpow_fused.cuh`)

The embed layer and the four hidden layers no longer go through cuBLASLt. They run a CUTLASS 3.x `sm_90a` kernel (`tpow::FusedGemm` in `tpow_fused.cuh`) that keeps the exact int32 accumulators in registers and applies `q` in the epilogue, so only int8 activations are written to HBM:

* Mainloop: stock `MainloopSm90TmaGmmaWarpSpecialized` picked by the collective builder for `int8 x int8 -> int32`, both operands K-major (`W` is row-major `out x in`, activations are row-major `rows x in`), TMA loads into swizzled shared memory, `wgmma.mma_async` `64xNx32` `S32S8S8` atoms, cooperative schedule with two consumer warpgroups and the persistent tile scheduler (grid = SM count, each CTA walks tiles).
* Problem mapping: `M = out` (rows of `W`), `N = batch rows`, `K = in`. `D` is column-major `M x N` with leading dimension `out`, which is exactly the row-major `rows x out` activation buffer the next layer reads as its K-major `B` operand.
* Epilogue: an epilogue visitor tree `Sm90EVT<Sm90Compute<RequantOp>, Sm90AccFetch, Sm90ColBroadcast<bias>>`. `Sm90ColBroadcast` reads the per-output `u32` bias (viewed as `int32`, same bits) along `M`; The bias of every fused layer is stored pre-multiplied (`premul_bias_kernel`: `b[j] * Q_MUL` mod `2^32`, once per seed in `fill_bias`), and `RequantOp` computes `(acc * Q_MUL + bK) >> 24`, which equals `q(acc, b)` exactly because `(c + b) * K == c * K + b * K` mod `2^32`; that is one multiply-add per output. It returns the int8 fragment directly, so the library's compute-to-output conversion is the identity. The head layer keeps its raw bias for `requant_kernel`. The int8 tile is staged in shared memory and written with a TMA store.
* Tile shapes: hidden layers use `256 x 192 x 128` CTA tiles (each consumer warpgroup owns two `64 x 192` atoms, 96 accumulator registers per atom per thread); the embed layer has `K = 64` and uses a `256 x 192 x 64` instantiation of the same template.
* Epilogue tile: `FusedGemm` takes an optional `EpiTile` template argument that is forwarded to the epilogue collective builder; the embed and hidden layers pass `128 x 192`, so a CTA tile is staged in shared memory and TMA-stored as two sub-tiles instead of the builder's automatic `128 x 32` ones.
* Tile order: `bind` sets the persistent scheduler's raster order to `AlongM` explicitly instead of leaving the default heuristic, which switches to `AlongN` whenever the problem has no more `N` tiles than `M` tiles. With `M` fastest, the CTAs running at the same time cover every row of `W_l` (16 MiB, L2-resident for the whole layer) and only a few `N` strips of activations, so activations stream through L2 once per layer.
* `NDEBUG` is defined before any include in `tpow_solver.cu`. Without it the CUTLASS device-side `assert`s compile to `__assertfail` calls and `ptxas` reports `C7510` (wgmma pipeline serialised across a function call).
* Each `FusedGemm` is bound once in `tpow_init` to fixed buffers (`W_l`, `b_l`, input activations, output activations), which builds the TMA descriptors on the host; `tpow_run` only launches the kernels. Layer `l` reads `x0` (`l = 0`) or `act[(l-1) & 1]` and writes `act[l & 1]`.
* The head (`out = 32`) stays on cuBLASLt plus `requant_kernel`; its int32 `C` is only `rows x 32`. `tpow_init` times every heuristic cuBLASLt candidate on the warm-up activations (`tune_layer_gemm`) and keeps the fastest; all candidates compute the same exact int32 product.
* Digest: for the `tpow-v1` shape (`m * h == 512`) `digest512_kernel` builds the 9 SHA-256 blocks of `"tpow/v1D" || seed || le64(unit) || y` from aligned 32-bit words of `y`; other shapes fall back to the byte-wise `digest_kernel`.
* Host waits: `cudaDeviceScheduleBlockingSync` plus `cudaEventBlockingSync` on the per-batch events, so the single host thread sleeps between batches.
* Batches are 7,920 units (126,720 rows = 660 `N` tiles of 192, no ragged tile). Every fused layer is then `16 x 660` tiles, a whole number (80) per SM, so all persistent CTAs finish a layer together. A partial final batch is computed in full and only the first `n - done` digests are emitted, so any `n_units` and any 64-bit `first_unit` work without special cases.

## Frontier and experiment log

Record actual measurements only. Leave unmeasured cells blank or `pending`; never copy H100 SXM TOPS into this table without re-running on H100 NVL.

| Date / commit | Hardware & CUDA | Command | Score (TOPS) | % peak | Spread | SM clock / Power / CPU | Hypothesis & change | Verdict |
|---|---|---|---:|---:|---:|---|---|---|
| 2026-12-03 / `42a1a70` + track addition | `NVIDIA H100 NVL` (pre-launch dev VM, persistence mode on, GPU confidential computing on), driver `570.211.01`, CUDA `12.8.1` (`nvcc 12.8.93`), user-level `bubblewrap 0.9.0` | `TPOW_BUILD_SANDBOX=required TPOW_QUIET_WORKER=1 ./benchmark.sh --track h100-nvl` | `646.732` | `38.72%` | `0.027%` | `1,191.5 MHz` SM (`2,619 MHz` mem) / `385.2 W` med (`405.3 W` peak), `68.0 C` max, `SW Power Cap` (`0x4`) / `1.002` max CPU cores | Untouched baseline (`tpow_solver.cu`, identical to `h100-sxm`): unfused cuBLASLt + separate `requant_kernel`, 512-unit batches; `official: true`, `bwrap` + `seccomp`, `512/512` conformance + `7,182/7,182` audits (`0` failures), drand round `34500473`. Worker init took `4.1-6.4 s` per trial (untimed), vs `0.3 s` on the pre-launch SXM host. Official launch-host baseline pending re-measurement | pre-launch ref |

## Known dead ends

(None recorded yet. Record reverted changes with measured deltas and root causes so future contributors and agents skip them.)

## Checks

* Run `tools/run-host-test.sh solvers/h100-nvl tests/vectors/tpow-v1.json 2` to check `__host__ __device__` helpers against KATs inside bubblewrap without a GPU.
* Run `TPOW_BUILD_SANDBOX=auto tools/build-solver.sh solvers/h100-nvl sm_90a build/check-h100-nvl` to verify ranked `sm_90a` compilation.
* Exact algorithmic speedups are allowed and welcome. Document them here.
* The fused kernel needs `-arch=sm_90a`; `build-solver.sh` already passes the CUTLASS include paths and `--expt-relaxed-constexpr`.
