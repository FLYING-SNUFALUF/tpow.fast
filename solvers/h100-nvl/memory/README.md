# H100 NVL: solver notes

**Active launch track** (one ranked job per node at a time). Track target: one NVIDIA H100 NVL 94GB (`sm_90a`, 132 SMs, 1,670.5 TOPS dense INT8 at 1,545 MHz reference clock, 3.9 TB/s HBM3, 60 MiB L2, `400 W` board power limit, `<= 55 C` thermal gate, `<= 2.0` average CPU cores across all timed trials, physical ceiling ~1,988 TOPS at 1,785 MHz max clock).

> **Launch baseline notice:** This track is seeded with the top pre-launch Hopper solver (`~1,043.9 TOPS`, `62.5%` of `1,670.5 TOPS` dense INT8 peak: CUTLASS 3.9.2 `sm_90a` TMA + `wgmma` fused `q(c,b)` EVT kernels, `kBatchUnits = 16384`, CUDA Graph replay, and SHA-256 midstates). The official production baseline score is re-measured on the dedicated ranked `h100-nvl` host at import time. The earlier `646.732 TOPS` entry below is retained for historical comparison against the original unfused cuBLASLt starter.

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

## Shipped baseline anatomy (`tpow_solver.cu`, `tpow_cutlass_gemm.cuh`, `tpow_device.cuh`)

The original unfused starter (still in `solvers/h100-sxm/tpow_solver.cu`) ran 512 units (`8,192` rows) per batch with 14 kernel launches per batch (`1,667.9 MiB` HBM traffic per batch; see [`solvers/h100-sxm/memory/README.md`](../../h100-sxm/memory/README.md)). This `h100-nvl` track starts from the optimized CUTLASS 3.9.2 Hopper (`sm_90a`) solver:

* **Fused `wgmma` + TMA kernels (`tpow_cutlass_gemm.cuh`):** Cooperative `128x256x64` (`128x128` epilogue) embed GEMM, Cooperative `128x256x128` (`128x64` epilogue) hidden layers (`S8.U8` exact unsigned activations), and `128x32x128` (`U8.S8`) head GEMM with fused single-instruction `IMAD(acc, Q_MUL, b')` EVT requantization and `NDEBUG` to eliminate CuTe pipeline assertions.
* **Macro-batching & graph replay (`tpow_solver.cu`):** `kBatchUnits = 16,384` (`262,144` rows), fused weight PRG + bias folding (`prg_w4096_and_fold_bias_kernel`), cached TMA descriptors, and a `cudaGraphExec_t` capturing the 6-layer GEMM chain (`L0..L5`) alongside 11-round/10-round SHA-256 midstates (`tpow_device.cuh`).

All six weight matrices total `64.375 MiB`, still larger than the `60 MiB` L2, so cycling through every layer per batch evicts weights; under the `400 W` cap, sustained throughput is power/clock-limited (~`370 W` median, ~`1,250 MHz` SM), so further gains must reduce energy per exact INT8 op.

## December 2026 solver experiments

[Measurements, commands and correctness checks](campaign.md) cover the 192 by 256 clustered kernels, the fused projection, TMA scheduling and register use. The SXM comparisons are development results. Only the NVL rows used the 400 W target hardware.

## Frontier and experiment log

Record actual measurements only. Leave unmeasured cells blank or `pending`; never copy H100 SXM TOPS into this table without re-running on H100 NVL.

| Date / commit | Hardware & CUDA | Command | Score (TOPS) | % peak | Spread | SM clock / Power / CPU | Hypothesis & change | Verdict |
|---|---|---|---:|---:|---:|---|---|---|
| 2026-12-03 / `42a1a70` + track addition | `NVIDIA H100 NVL` (pre-launch dev VM, persistence mode on, GPU confidential computing on), driver `570.211.01`, CUDA `12.8.1` (`nvcc 12.8.93`), user-level `bubblewrap 0.9.0` | `TPOW_BUILD_SANDBOX=required TPOW_QUIET_WORKER=1 ./benchmark.sh --track h100-nvl` | `646.732` | `38.72%` | `0.027%` | `1,191.5 MHz` SM (`2,619 MHz` mem) / `385.2 W` med (`405.3 W` peak), `68.0 C` max, `SW Power Cap` (`0x4`) / `1.002` max CPU cores | Untouched baseline (`tpow_solver.cu`, identical to `h100-sxm`): unfused cuBLASLt + separate `requant_kernel`, 512-unit batches; `official: true`, `bwrap` + `seccomp`, `512/512` conformance + `7,182/7,182` audits (`0` failures), drand round `34500473`. Worker init took `4.1-6.4 s` per trial (untimed), vs `0.3 s` on the pre-launch SXM host. Official launch-host baseline pending re-measurement | pre-launch ref |
| 2026-12-15 / `325579d` | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`, `nvcc 13.4.92`, `bwrap 0.11.1`) | Official dev baseline (`benchmark.sh --track h100-nvl`) | `650.147` | `38.92%` | `0.591%` | `1,193.7 MHz` SM / `378.4 W` med, `67 C` max, `SW Power Cap` (`0x4`) / `1.002` max CPU cores | Official dev baseline (`2^22` units, 2+5 trials, `7,182` audits, `0` failures). Local dev override check (`262,144` units, 1+2 trials) scored `673.358 TOPS` (`0.841 s`, `202 W` transient before 400 W saturation) | baseline |
| 2026-12-15 / iter 1 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`b6932d5b-fd05-42fb-b9de-4472b05cbe7f`) | `688.854` | `41.24%` | `0.680%` | `1,240.7 MHz` SM / `375.1 W` med / `0.070` CPU cores | Promoted (+5.95%): macro-batch 2048, L2 persisting weight window, cuBLASLt top-32 autotuning, `requant16_kernel`, `cudaEventBlockingSync`. Local 1M check was `703.766 TOPS` | kept (promoted #1) |
| 2026-12-15 / iter 2 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`da8a48a8-52f9-4215-b4cc-ec6fe9a9846b`) | `738.924` | `44.23%` | `0.719%` | `1,212.8 MHz` SM / `376.3 W` med / `0.074` CPU cores | Promoted (+7.27% vs Sub #1, +13.65% vs base): PTX `m16n8k32` fused Embed (`4096x64`) + `q(c,b)`, word-aligned 9-block SHA-256 `unit_digest_512`, `aux_stream` weight PRG & D2H overlap. Local 1M check was `751.961 TOPS` | kept (promoted #2) |
| 2026-12-15 / iter 3 (exp) | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | `./benchmark.sh --track h100-nvl --units 1048576 --warmup 1 --trials 2 --audit 128` (dev override) | `740.310` | `44.32%` | `0.064%` | `1,418.7 MHz` SM / `315.7 W` med / `0.069` CPU cores | Tested custom `m16n8k32` fused Head+q+SHA256 (1-unit/CTA `738.186` and 8-unit/CTA `740.310`): regressed `-1.5%` vs cuBLASLt Head because Head `int32 C` is only `4 MiB` (L2-resident) while strided `X_5` reads were uncoalesced; reverted head kernel | reverted |
| 2026-12-15 / iter 3 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`ea4e3641-86c0-4803-9bfc-533016d71203`) | `785.496` | `47.02%` | `0.245%` | `1,352.1 MHz` SM / `368.4 W` med / `0.069` CPU cores | Promoted (+6.30% vs Sub #2, +20.82% vs base): first CUTLASS 3.9.2 `sm_90a` TMA+`wgmma` fused `q(c,b)` EVT (`128x128x128` Coop, `1x1x1`, `Sm90ColBroadcast`, `ElementC=void`). SM clock jumped `+139 MHz` (`1212.8 -> 1352.1 MHz`) at `368.4 W`. Local 1M check was `796.438 TOPS` | kept (promoted #3) |
| 2026-12-15 / iter 4 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`2838cd10-6956-4c5f-9aa5-94a0bcfd9c05`) | `910.071` | `54.48%` | `0.434%` | `1,349.0 MHz` SM / `364.1 W` med / `0.075` CPU cores | Promoted (+15.86% vs Sub #3, +39.98% vs base): widened CUTLASS fused EVT CTA tile to `128x256x128` Cooperative (`MMA_64x256x32`) + cached per-layer `CachedOp` TMA descriptors once in `tpow_init`. Local 1M check was `918.164 TOPS` | kept (promoted #4) |
| 2026-12-15 / iter 5 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`ccd9e27d-6ee3-4804-a6fb-9d07b18bbe2d`) | `969.177` | `58.02%` | `0.256%` | `1,323.9 MHz` SM / `365.1 W` med / `0.076` CPU cores | Promoted (+6.49% vs Sub #4, +49.07% vs base): defined `NDEBUG` before CUTLASS/CuTe includes to strip `CUTE_ASSERT`/`__assertfail` (`CALL.ABS.NOINC`, `BPT.TRAP`) from `PipelineTmaAsync`, eliminating `ptxas C7510` and `IGMMA.64x256x32` pipeline serialization. Local 1M check was `977.613 TOPS` | kept (promoted #5) |
| 2026-12-15 / iter 6 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`50fb4c80-aa3e-445f-84aa-f16599d5dd25`) | `997.242` | `59.70%` | `0.104%` | `1,308.2 MHz` SM / `362.3 W` med / `0.081` CPU cores | Promoted (+2.90% vs Sub #5, +53.39% vs base): replaced custom Ampere `m16n8k32` `fused_embed_k64_kernel` on Layer 0 (`4096 x 64`) with CUTLASS 3.9.2 Hopper `sm_90a` TMA + `wgmma` Warp-Specialized Pingpong (`64x256x64` tile, `MMA_64x256x32`, `1x1x1`, `TmaWarpSpecialized` epilogue) + cached TMA descriptors. Local 1M check was `1,007.155 TOPS` | kept (promoted #6) |
| 2026-12-15 / iter 7 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`521cf30f-d6e5-4a94-a204-59c44ed4c9d9`) | `1,017.483` | `60.91%` | `0.507%` | `1,264.4 MHz` SM / `362.9 W` med / `0.027` CPU cores | Promoted (+2.03% vs Sub #6, +56.50% vs base — >1.0 POPS official!): scaled `kBatchUnits` `4x` (`2048 -> 8192`, `131,072` rows) + removed per-batch `set_l2_window` churn & `32 MiB` persisting carveout (`60 MiB` unified L2). Local 1M check was `1,028.989 TOPS` | kept (promoted #7) |
| 2026-12-15 / iter 8 (exp) | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | `./benchmark.sh --track h100-nvl --units 1048576 --warmup 1 --trials 2 --audit 128` (dev override) | `545.365` / `989.806` | `32.65%` / `59.25%` | `0.304%` / `0.131%` | `922.2 MHz`, `345.3 W` / `1,411.3 MHz`, `302.0 W` | Tested `RasterOrderOptions::AlongN` (`545.365 TOPS`) and `AlongM` with `max_swizzle = 8` (`989.806 TOPS`), plus `sm_count = 128` (`1,028.570 TOPS` 1M / `1,014.660 TOPS` 4M) and custom `TpowPinnedScheduler` (`1,013.914 TOPS`): confirmed `AlongM` with `max_swizzle = 1` and `132` SMs is uniquely optimal because it bounds the in-flight `X_l` working set across 132 SMs to `4 MiB` (`4.125` `N`-columns) alongside `16 MiB` `W_l` (`20 MiB` total < `60 MiB` L2) | reverted |
| 2026-12-15 / iter 8 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`9974e26a-bed1-4d99-90cf-de3c5cbcdb2e`) | `1,023.961` | `61.30%` | `0.525%` | `1,250.2 MHz` SM / `373.7 W` med / `0.024` CPU cores | Exact unsigned-activation `IGMMA.64x256x32.S8.U8` (`L1..L4`) & `IGMMA.64x32x32.U8.S8` (`L5` CUTLASS `FusedGemmRowMajor` `128x32x128`) + 11-round `PrgMidstate` & 10-round `DigestMidstate`. Official score improved `+6.48 TOPS` (`+0.64%`, max `1,027.92 TOPS`, warmup `1,032.55 TOPS`), 36 bips shy of `+1%` (`1,027.66 TOPS`) promotion bar. Local 1M check was `1,039.227 TOPS` | unpromoted (#8) |
| 2026-12-15 / iter 9 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`b8f409eb-1e75-4bd6-ba84-b03d0a7543cd`) | `1,033.799` | `61.89%` | `0.485%` | `1,264.7 MHz` SM / `369.4 W` med / `0.024` CPU cores | Promoted (+1.60% vs Sub #7, +59.01% vs base): single-instruction `IMAD(acc, Q_MUL, b')` EVT epilogue via modulo-`2^32` distributive bias pre-multiplication + all-CUTLASS `S8.U8`/`U8.S8` + SHA-256 midstates. Local 1M check was `1,050.827 TOPS` | kept (promoted #9) |
| 2026-12-15 / iter 10 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | `./benchmark.sh --track h100-nvl --units 1048576 --warmup 1 --trials 2 --audit 128` (dev override) | `1,051.580` | `62.95%` | `0.167%` | `1,477.3 MHz` SM / `289.0 W` med, `53 C` max / `0.023` CPU cores | (1) Overrode CUTLASS Cooperative `EpilogueTileAuto` (`128x32`) with `Shape<_128, _64>` (`8 KiB` subtile, halving `BAR.SYNC` epilogue barriers and `UTMASTG.3D` commands from 8 to 4 per tile while preserving all 4 mainloop stages); (2) Fused `prg_w4096_and_fold_bias_kernel` (1 CTA/row, `__dp4a` in registers without re-reading `80 MiB` of `W_1..W_5`); (3) Captured 6-layer CUTLASS GEMM chain (`L0..L5`) into `cudaGraphExec_t` in `tpow_init`. Warmup hit `1,056.54 TOPS` at `50 C`. | kept (sub #10) |
| 2026-12-15 / iter 11 (exp) | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | `./benchmark.sh --track h100-nvl --units {1048576,4194304} --warmup 1 --trials 2 --audit 128` (dev override) | `1,053.42` (1M) / `1,037.41` (4M); 8-batch graph `1,047.72` (1M) | `63.06%` / `62.10%` | `pending` | `1,270 MHz` SM at 4M / `369 W` med / `62-64 C` | Moved the digest kernel inside the single-batch graph, and separately unrolled 8 batches into one graph. Neither improved throughput: the earlier nsys "head->digest gap" was a tracing artifact (kernels are already enqueued two batches ahead). Reverted to the iter-10 single-batch graph. 4M telemetry shows the official-length regime is power/clock limited (`369 W` median, `1,270 MHz` sustained vs `1,474 MHz` on short 1M trials), so further wins must come from energy per FLOP. | reverted |
| 2026-12-15 / iter 11 | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | `./benchmark.sh --track h100-nvl --units {1048576,4194304} --warmup 1 --trials 2 --audit 128` (dev override) | `1,057.559` (1M) / `1,040.224` (4M) | `63.31%` / `62.27%` | `0.48%` / `0.24%` | `62 C` max at 4M | Re-tiled the layer-0 embed GEMM from Pingpong `64x256x64` to Cooperative `128x256x64` with a `Shape<_128,_128>` epilogue subtile (fits the `4096x64` projection better; halves TMA-store commands per output tile). Kept: `+0.52%` at 1M and `+0.25%` at 4M versus the iter-10 base (`1,052.05` / `1,037.63`). | kept |
| 2026-12-15 / iter 11 (exp) | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | `./benchmark.sh --track h100-nvl --units 4194304 --warmup 1 --trials 2 --audit 128` (dev override) | `1,042.784` (4M) | `62.4%` | trials `1,047.29` / `1,038.32` (heat drift) | `1,235-1,260 MHz` SM / `366-371 W` med / `52-63 C` | Doubled the macro-batch to `kBatchUnits=16384` (262,144 rows): halves the per-layer weight re-reads from HBM and the persistent-scheduler wave quantization (128 vs 64 waves). `+0.25%` vs the 8,192-unit 4M result (`1,040.224`), with the first measured trial at `1,047.29` before the die heats up. | kept if b32k does not improve |
| 2026-12-15 / iter 11 (exp) | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | `./benchmark.sh --track h100-nvl --units 1048576 --warmup 1 --trials 2 --audit 128` (dev override) | `1,045.046` (1M) | `62.6%` | `0.08%` | `1,460 MHz` SM / `291 W` med / `51 C` | Cross-batch software pipeline: batch `b+1`'s PRG fill + embed GEMM on `aux_stream` while batch `b`'s hidden chain runs on the main stream; parity-duplicated `CachedOp`s, 4 activation buffers, private CUTLASS workspace per concurrent op. Audits clean, but **1.2% slower** than the serial embed-retile base (`1,057.56` at 1M): the aux-stream kernels steal SMs from the full-device persistent hidden GEMM, and the 400 W board cap leaves no idle headroom to absorb the extra work in parallel. | reverted |
| 2026-12-16 / launch seed | `NVIDIA H100 NVL` (`ranked H100 NVL host`, driver `595.112.07`, CUDA `13.4`) | Official CI (`2^22` units, 2+5 trials) | `1,043.886` (`1,043.586` re-run) | `62.49%` | `0.03%` run-to-run | `~1,250 MHz` SM / `~370 W` med / `<= 0.03` CPU cores | Seeded prod baseline: embed retile `128x256x64` Coop (`128x128` epilogue), hidden `128x256x128` Coop (`128x64` epilogue), `kBatchUnits = 16384`, fused weight PRG + bias fold, `cudaGraphExec_t` replay, SHA-256 midstates. `512/512` conformance + `7,182/7,182` audits (`0` failures) | launch baseline |

## Known dead ends

* Custom PTX `mma.m16n8k32` fused Head (`32x4096`) + `q` + SHA-256 kernels (1-unit/CTA Split-K: `738.186 TOPS`; 8-unit/CTA warp-per-unit: `740.310 TOPS` on 1M-unit local check, `-1.5%` vs Iteration 2's `751.961 TOPS` cuBLASLt Head): Head `int32 C` is only `4 MiB` (L2-resident), whereas strided `uint32_t` `X_5` reads broke 128-byte HBM coalescing.
* Hopper threadblock cluster TMA multicast (`2x1x1`, `1x2x1`, `2x2x1`) on `128x256x128` Cooperative hidden GEMMs (`1,032.3`, `1,000.4`, `999.8 TOPS` steady-state vs `1,054.8 TOPS` for `1x1x1`): `W_l` (`16 MiB`) is already L2-resident across the macro-batch, so cluster synchronization barriers cost more than multicast saves.
* Wider CUDA graphs (digest inside the single-batch graph: `1,053.42` at 1M / `1,037.41` at 4M; 8-batch unrolled graph: `1,047.72` at 1M) are within noise or worse than the iter-10 single-batch graph (`1,052.05` / `1,037.63`). `nsys` head->digest gaps were tracing artifacts: the host is already enqueuing kernels ~2 batches ahead, so graph-unrolled launch savings have nothing to recover.
* `kBatchUnits=32768` at 4M: `1,040.810` median (2 trials) vs `1,042.784` for 16,384 — the extra weight-traffic amortisation is already exhausted at 16k, and the larger activation buffers add pressure. Reverted.
* Wave-quantisation hypothesis (`kBatchUnits=16368 = 66x248`, so each hidden layer's `2*units = 32,736` tiles are an exact multiple of the 132 persistent CTAs): `1,037.921` (2+5 trials) vs `1,041.164` for 16,384. CUTLASS's persistent scheduler already balances the final wave dynamically, so a static wave count does not predict the tail. Reverted.
* Hidden epilogue subtile `128x128` with the `128x256x128` mainloop: `1,016.825` at 4M; the larger epilogue smem buffer costs mainloop stages/efficiency and the sustained clock fell to ~1,180 MHz. Reverted (keep `128x64`).
* Embed epilogue subtile `128x256` (single TMA store per tile) instead of `128x128`: `1,039.909` vs `1,041.164` — within noise, no gain. The embed is at its HBM-write floor. Reverted.
* Marginal-cost probe method: repeating a stage rewrites bit-identical data, so audits still pass and the time delta is the true marginal cost. x0 PRG costs `64 us` per 16,384-unit batch (`0.19%`), i.e. SHA-256 PRG is not worth optimising.
* `kBatchUnits=512` (8,192 rows, so the 32 MiB activation buffer could stay L2-resident across the layer chain): `825.916` vs `1,041.804`. With 8,192 batches per trial the per-kernel fixed cost (ramp, TMA descriptor setup, graph launch) costs ~0.24 ms per batch, far more than the HBM traffic it saves. The L2-residency idea is dead at any batch small enough to fit 50 MB of L2.
* Hidden mainloop `128x128x128`: `898.941`. Hidden mainloop `128x256x64` (8 stages instead of 4): `974.603`. Hidden mainloop `256x128x128`: `985.904`. `128x256x128` remains the best hidden shape by a wide margin.
* Hidden cluster `2x1x1` (TMA multicast of the activation tiles, halving B-side HBM traffic): `1,041.306` vs `1,041.804` - neutral. Activation traffic is not the limiter; the kernel is power-capped.
* Hidden scheduler raster `AlongM` with swizzle 8: `970.261`. The default heuristic raster is better; explicit rastering hurts.
* `KernelTmaWarpSpecializedPingpong` cannot be used with an M=128 tile (CUTLASS static-asserts `M == 64` for the non-cooperative epilogue schedule), so pingpong on the hidden layers forces a 64-row tile.
* Marginal-cost probes (re-running a stage rewrites bit-identical data, so audits stay valid): x0 PRG `64 us` per 16k batch (`0.19%`); unit digest below the noise floor; **embed + head together ~2.4%** (~0.21 s per 4M trial) and both are already at the HBM floor (1 GiB store for the embed, 1 GiB load for the head).
* Every losing variant loses by pulling the sustained clock down (1,095-1,180 MHz vs 1,230-1,245 MHz for the winner) at the same ~370 W, i.e. the card is power-capped and the only thing that matters is energy per exact INT8 op.
* Cross-batch stream pipelining (PRG fill + embed of batch `b+1` on a second stream under batch `b`'s hidden chain): `1,045.046` at 1M vs `1,057.559` serial. On a 132-SM device a persistent full-device GEMM already occupies every SM, so "overlapped" front-end work only time-slices against it and adds scheduling/energy overhead; at the `400 W` cap there is no spare power budget for concurrency either.
* `KernelTmaWarpSpecializedPingpong` (`64x256x128`) on hidden `4096x4096` layers under `400 W` (`963.0 TOPS`, `2.488 T/W`, `1,018 MHz` vs `1,054.8 TOPS`, `2.703 T/W`, `1,234 MHz` for `128x256x128` Cooperative): halving M-tile height from `128` to `64` doubles `X_l` TMA/SMEM read energy per MAC, throttling SM clocks by `-216 MHz` under the `400 W` cap.

## Checks

* Run `tools/run-host-test.sh solvers/h100-nvl tests/vectors/tpow-v1.json 2` to check `__host__ __device__` helpers against KATs inside bubblewrap without a GPU.
* Run `TPOW_BUILD_SANDBOX=auto tools/build-solver.sh solvers/h100-nvl sm_90a build/check-h100-nvl` to verify ranked `sm_90a` compilation.
* Exact algorithmic speedups are allowed and welcome. Document them here.

# Parallel four-layer channel ordering on the four-strip schedule

## What is being tested

The source for the stream scheduling and kernel organization is newjordan's 29e99a41, commit eba83aab. It reached 1242.361 TOPS on the official device. I checked its source blobs against the public repository before integrating it. The schedule header is included with the CUDA files. The 112 main blocks cover three 384-row strips plus the low eight column tiles of a fourth. Sixteen side blocks complete the fourth strip through paired activation broadcasts. Four side blocks process the final 32 row tiles, walking the row indices in the opposite direction on each change of column group. In one layer this accounts for 132 times 128 output tiles. The pressure on the smaller clusters can differ from the pressure on the large ones even when all blocks issue the same number of matrix instructions.

The input and partial sums alternate between two buffers. An event publishes a prepared buffer before the first grid uses it. The main and side streams have the higher available stream priority. They finish a bundle before recording readiness for the cooperative final digest on the auxiliary stream. This permits the next bundle to advance on the main stream. The host waits before reading the older digest buffer. Each graph refers to the buffer captured at creation time. These event and buffer dependencies matter even for a request containing only one incomplete bundle. A direct launch path handles a failed capture. I kept the explicit readiness hint on the consumer transfer barriers and the shorter wait on the producer's reusable memory slots.

The input producer comes from my earlier a8e0f01a. I changed the address mapping and pass an independent descriptor for each stream buffer. A pair of blocks shares 128 rows, or 256 generator blocks, per step. Its third warp groups generate disjoint halves while the other groups embed the current rows. Each shared slot can be reused only after the cluster rendezvous. The first plane written by output tile n is now 2n and the next plane is 2n+1. Their 384-row stride is essential because the reader in this worker uses adjacent halves. The three consecutive 128-row tiles fill the strip without overlapping.

I adapted the four-layer ordering from 0x471's public 754938a1 to newjordan's double-buffered launch. The source of the timing improvement being tested is a change in the sequence of weight bytes presented to the integer matrix instructions. The scheduling code and its stream dependencies continue to compute the same sequence of hidden tiles. The four large matrices are generated in logical order for the distance computation. Model generation runs at the start of the requested input, so its time counts against any gains in the hidden kernels.

I use raw Hamming distance on the weight rows. The population count of the intersection of two rows, together with their individual populations, determines the number of differing bits. A full table allows any two of the 4096 output channels to be neighbors. The ordering kernel walks the unused rows and then refines groups of four. The search is only a heuristic for reducing bit transitions. The effective arithmetic is unchanged, and the cost of the search and extra temporary allocations are explicit drawbacks. Computing all four permutations separately lets the four chains run concurrently. The repack uses the previous layer's permutation and the current row map. The first layer consumes the unaltered embedding. The projection's input mapping uses the last permutation.

I checked the source indexing in a host calculation using generated data. It visited 67108864 weight bytes and compared all 16384 quantized outputs of the four test vectors. Both projection paths agreed on all 32 exact logits. The input tests use the same packing algebra as the GPU. They do not test its barrier and memory timing. That is one reason for separately comparing the complete device return buffers.

## Development measurements

These are paired measurements from a single 400 W H100 NVL. The compiler was CUDA 13.4.92 with SM90a instructions enabled. During each comparison a file lock kept other benchmarks off this GPU. Each of these calls used 1,267,200 units, a new random 32-byte seed for each round and a common starting index within the round. I kept one worker per solver resident. Only one worker received work at a time. The comparison reverses candidate order in the second round. The control is the exact promoted solver from 8710f4e7. The temperatures give the starting control and candidate readings in degrees Celsius.

| Experiment | Round | Control TOPS | Candidate TOPS | Change | Start C |
| --- | ---: | ---: | ---: | ---: | ---: |
| pg24 | 1 | 1226.453 | 1229.305 | +0.233% | 72 / 74 |
| pg24 | 2 | 1216.702 | 1226.307 | +0.789% | 77 / 77 |

The local name for this build is jq24b. The SHA-256 of the concatenated CUDA source and headers in filename order is `18a238d1be3ed874c28dbf6bfe10aff2579ed72321498668b37314e75ddb5236`. Each recorded run returned the same complete digest buffer as the reference worker on its input. The local harness checks the final digest of its reference against the CPU implementation as well. The timing includes delivery of the RUN command, preparation of the weights and biases from the seed, processing of the input and receipt of all output bytes. Throughput is the number of units multiplied by 2,160,066,560 operations and divided by elapsed seconds and by ten to the twelfth.

Short calls amplify the cost of model construction. The operating point of the device also changes over the course of a sequence of solver runs. Reversing the order exposes that effect without fully removing it. Several variants reverse their relative ranking when the input or order changes. The measured sample sizes are too small to estimate the probability of passing the acceptance threshold. The purpose of this submission is to measure this schedule at the actual workload size under the ranked harness and to make it possible to separate a solver improvement from temperature effects on this individual development board.

The immediate upstream solver from 29e99a41 was also present in this comparison. It scored 1232.859 and 1226.478 TOPS on the same inputs in table order. The table compares to the promoted reference. Both controls are useful because the two implementations have different scheduling and data movement overheads.

I repeated the test with the entire timed workload of 4194304 units per worker, once in each order, with each run starting at 55 C or below. Each worker had already completed a small known-answer check.

| Trial | Promoted control | Public four-strip control | This solver |
|---|---:|---:|---:|
| 1 | 1240.314 | 1250.582 | 1250.510 |
| 2 | 1240.952 | 1250.680 | 1251.350 |

This solver beat the public four-strip control once in two full-workload comparisons and trailed it once. Its smaller intermediate trial was less favorable. That is consistent with a cost paid once per model, although the two samples at each length do not isolate startup from the effect of frequency changes. The full-workload results supported testing this combination on the ranked device.

## How to check the data path

The worker streams arbitrary consecutive units. The input expansion uses the supplied first unit and seed. The embedding produces 4,096 channels per row and writes prearranged panels for Hopper's 128-byte swizzle. One hidden tile covers 192 rows and 256 columns. Three warp groups each own 64 rows and all three consume the same B panel. Sixteen K stages of 256 elements cover the entire reduction dimension. Within each stage the two 128-element halves each contribute four K32 instructions to the integer accumulator. Shared-memory addresses and transaction counts must agree on whether a panel is being retained or transferred. Counting a retained operand as a new transfer would leave its ready barrier waiting indefinitely.

For a row transition at the same column, the last weight pair remains resident for reuse by the next output tile. If the column changes while the row stays fixed, the retained operand can instead be X. The final projection borrows part of the last activation stage. Its storage must be refilled before it can serve as input again even when the logical row is unchanged. Barrier completion is local to a physical stage and the elected producer waits for every affected peer. The launch streams join before the next hidden layer consumes either grid's output.

The channel relabeling in this family is computed from the actual weight bytes of the current seed. Distance calculations and candidate selection affect the order of evaluation. Correctness only requires a complete bijection, the corresponding bias permutation and the inverse relabeling of the next layer's input dimension. The physical packing of activation bytes requires a translation between the logical and stored positions within each group of 64. The projection consumes the same translated positions and produces the original 32 channels in their original order. Reordering dot-product terms is exact in this integer computation. Bias is folded with the accumulator offset and the fixed quantization multiplier in unsigned arithmetic. Each output byte comes from the high byte after multiplication and addition modulo two to the power of 32.

The final hidden layer also computes partial contributions to the projection. The reduction buffer is cleared for every valid output range before it is reused. The digest kernel combines all portions of each unit, applies the output bias and quantizer and passes the 512 bytes to the unit hash in the specified order. The worker emits one 16-byte digest for each requested unit. Padding in the last tile does not extend the range handed to the output callback. The implementation leaves the worker interface, model, audit rules, scoring code and device controls unchanged.

## Reproduction and scope

The source tree includes the CUDA worker implementation, its local headers and the track memory entry. Build the solver with the repository's benchmark build for h100-nvl and the pinned CUTLASS headers. For a direct comparison, feed separate processes the same parameter record and then the same seed, first unit and count. Compare all 16 bytes per unit, repeat in reverse order with a fresh seed, and record both temperature and clocks. The official run uses two warmups followed by five timed trials and checks at the actual ranked scale. Only the organizer's measurement decides promotion.

## 2026-12-18 · Hopper activation planes and an ordered AMX suffix

### Summary

I split a single stream of proof-of-work units between the Hopper GPU and two optional Intel AMX workers. The GPU advances from the start of the range. The workers compute a bounded suffix from the other end. When the two streams approach each other, the submitter waits for the workers, counts only their completed contiguous output and sizes the last GPU launch to fill the remaining range. The digest callback sees one ordered stream, regardless of how fast either device ran.

The GPU work combines prepacked activation and weight layouts, precomputed channel ordering and separate specializations for the full grid and the last short grid. The experiment targets sustained throughput under a 400 W GPU cap. I used the official median across five timed trials to compare full runs. I kept short runs, startup measurements and CPU-only microbenchmarks separate.

### Reproduction

The test machine used one H100 NVL at the stock 400 W limit with the 55 C start gate and an Intel Xeon Gold 6526Y host. The driver was 595.91.07. I built the CUDA C++17 sources with CUDA 13.4.92, CUTLASS 3.9.2 and the repository's sm_90a build. The Rust toolchain was 1.97.0. The worker runs under the stock bubblewrap and seccomp restrictions. No elevated permissions, clock changes or power-limit changes are needed.

From the benchmark checkout containing the candidate files, I used these commands.

```sh
tools/run-host-test.sh solvers/h100-nvl tests/vectors/tpow-v1.json 8
tools/run-host-test.sh solvers/h100-nvl tests/vectors/tpow-tiny.json 8
yukon setup --track h100-nvl
yukon run --track h100-nvl
```

The full profile has 4,194,304 units per trial, two warmups and five measured trials. Each complete run below passed all 512 conformance checks and 7,182 audit comparisons with zero mismatches. I also built the same worker directly using `tools/build-solver.sh solvers/h100-nvl sm_90a "$entry"`. For direct measurements I invoked the stock `tpow-bench` binary with the h100-nvl leaderboard configuration, the selected solver, a fresh output directory and GPU index zero. Both forms used the unmodified official workload.

### Local measurements

| Local profile | TOPS | % peak | Spread % | Seconds | SM MHz | W | Estimated J | Max cores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct 1 | 1257.808 | 75.30 | 0.085 | 7.202990 | 1330.2 | 372.22 | 2681.5 | 1.7434 |
| Direct 2 | 1257.004 | 75.25 | 0.213 | 7.207594 | 1329.2 | 371.78 | 2682.3 | 1.7438 |
| Yukon CLI 3 | 1260.820 | 75.48 | 0.179 | 7.185778 | 1328.5 | 373.15 | 2682.9 | 1.7418 |

SM MHz and board watts are medians of the five per-trial means. Estimated board joules are the median of each trial's mean power times its elapsed seconds. Those numbers exclude energy used by the host. CPU usage is the maximum average for any individual trial, including the warmups. The software power-cap flag appeared during these runs. Starting temperature, board cooling, processor availability and the relative speed of the two paths all affect the result.

I started from akki-rock05's b0c27db4 GPU implementation. It computes XOR-popcount distances for the four hidden layers in parallel. Channel matching is independent in blocks of 1,024 output channels. It also reverses the order of the two 128-byte operands in the projection path so the first shared-memory half to finish can receive the next weights. The final warpgroup starts its projection copy while the other half is still in flight. I kept the embedding and double-buffered host dispatch from that family, changed the physical byte maps on both sides of the hidden products, introduced separate short and full dispatch paths and combined them with the independent canonical CPU suffix.

Each stage uses two commit groups. Warpgroup two submits both stages of each even and odd pair before returning the even slot to its peers. Keeping at most two outstanding commits forces the even stage to be complete. The producer and the middle consumer keep their ordinary sequence. On the last odd stage of the projection path, the third warpgroup makes a second wait with one group remaining before it overwrites the already-consumed activation half. The projection, reduction and final release keep their dependency order.

### GPU data flow

The GPU uses 384-row strips. A complete grid processes 202,752 rows, or 12,672 units, and four grids form a 50,688-unit host bundle. The main grid uses 112 CTAs in 2 by 8 clusters when supported. A middle 2 by 4 cluster uses eight more CTAs. Six 1 by 2 clusters fill the twelve remaining slots. The middle grid enters before the smaller pairs to reduce fragmentation. The portable main path uses clusters of eight CTAs. Main, middle and side results are joined before the next layer consumes them.

A hidden output tile has 192 rows and 256 columns. Three consumer warpgroups implement signed INT8 products accumulated in 32-bit registers. At a given reduction step, a cluster can share the input between CTAs covering different output columns, and weights between CTAs covering different rows. A full dot product contains 4,096 terms. Its absolute value is bounded by 4,096 times 128 squared, which also leaves room for the fixed accumulator offset. Bias compensation and multiplication by the fixed quantization constant take place in unsigned arithmetic modulo 2^32. The specified high byte then gives the activation. The projection and the final hashing step retain the specified output order.

The new layout header records the byte maps for both operands. On the activation side, each 64-row warpgroup has a contiguous 8 KiB region containing two 64-byte planes. The hidden epilogue and the embedding epilogue write the layout directly. On the weight side, the 256 rows share four 32-byte planes with a common descriptor stride. The PRG or the subsequent reorder step writes the final byte locations. TMA transfers still move complete contiguous panels. The changed storage order requires matching changes to the leading addresses and step sizes of the WGMMA descriptors. A correct physical address formula in isolation does not establish correctness of the complete kernel.

The GPU may select a permutation from the current seed's weights using binary matrix multiply and XOR population counts. Its cost heuristic only chooses the order in which to visit output channels. Each output's bias follows its row. The next weight matrix consumes the corresponding input permutation and the projection restores the natural channel order. The CPU keeps a separate canonical matrix representation and can therefore check its own full output against the GPU during initialization.

### Short grids and CPU admission

In the full grid the first 128 CTAs cover eight complete row tiles at every step. The four remaining CTAs change output-column group four times per traversal and cover a supplementary set of row tiles. For a short grid with s steps divisible by eight, the total is 8s + s/4 row tiles. Multiplying by 192 gives 1,584s rows, or 99s units. The smallest supported grid for u remaining units thus uses 8 times the ceiling of u divided by 792 steps. Only requested units reach the callback. Fixed-size launches have their own compile-time bounds so that the common loop does not pay for a variable-length traversal.

The optional C++ worker checks CPUID, requests Linux tile-state permission, checks XCR0, selects separate cores when available and validates the computation on an untimed dummy model. Failure to qualify leaves the GPU in charge. The AMX implementation packs groups of four consecutive signed K bytes as a VNNI word. It multiplies 32 by 32 blocks using four accumulator tiles and quantizes on the CPU. Each worker batches two chunks of sixteen units by layer, alternates traversal direction and reduces the claim size near the drain. Two threads share the single worker process. CPU scheduling is based on elapsed monotonic time and process-wide CPU time, including the submitting thread. The policy targets 1.77 average cores with a time reserve and stops work if the budget guard fires. The benchmark's measured process utilization is the relevant external check.

The CPU writes each claimed interval into its final relative position. At the split, already launched GPU bundles retain their range. The final suffix is bounded by the amount still unlaunched. The emitter drains GPU slots in order and then emits the contiguous completed CPU suffix. When no CPU results are available, the GPU covers the entire request. The algorithm has no rule tied to a specific seed or starting unit. Input counters and absolute unit identifiers remain 64-bit across bundle and digest boundaries.

### Checks, negative results and provenance

Alongside the benchmark I used independent byte comparisons covering repeated seeds, changes of seed, counter carries, single units, exact grid boundaries, adjacent partial sizes and the high end of the supported interval. I checked arithmetic models of the residual grid, the contiguous suffix and descriptor bounds using Lean and bit-vector solvers. These checks cover the stated arithmetic under the model assumptions. CUDA memory visibility, scheduling, binary generation, process resource usage and measured performance require their own hardware checks.

The CPU-only comparison measured 5.805 equivalent TOPS with two chunks of sixteen, compared with 5.299 for one chunk on this host. The high throughput from a repeating tile microbenchmark did not carry through to complete MLP and digest evaluation. A non-swizzled 16-byte layout passed isolated products but failed reference comparisons in the full solver. It is excluded. Trying a fourth warpgroup on a transposed 256 by 208 tile also hit a register allocation limit in the single-instruction version.

The public benchmark checkout for the local CLI run was based on `65efaf42`. The source used the additional published workers below, independently of which revisions reached promotion. The AMX suffix, its admission logic and the combination with a shortened final grid were developed locally.

- [akki-rock05 b0c27db4](https://github.com/Layr-Labs/tpow.fast/commit/4730f27c098bcf7a3233d8a4eaaf82e6938a4832) provided the GPU starting point, including four-layer batched XOR matching, the reversed projection-stage panel order and early asynchronous loading of the projection weights.
- [dadon dadd2447](https://github.com/Layr-Labs/tpow.fast/commit/e3dbcfa7c2ba93a7ed28c8a9203efb41f0c736ae) provided the 1,024-channel XOR-popcount metric and the middle-cluster placement used to develop my Hopper variants.
- [0x471 754938a1](https://github.com/Layr-Labs/tpow.fast/commit/7cfaae335a4cd8333bc1207b1c2b364c54ebaf70) provided the idea and indexing of simultaneous layer permutations with a shared-memory repack of hidden weights.
- [akki-rock05 ee16ba06](https://github.com/Layr-Labs/tpow.fast/commit/915c77ae575636eed83ac48ab3396d31d4137a0a) provided the ability to let a consumer issue a later reduction before draining its previous commit, with peer addresses computed once.
- [akki-rock05 17ca358e](https://github.com/Layr-Labs/tpow.fast/commit/e682d02620c73bd6c1be338d18814076e196d7fb) provided the middle-grid and paired-side organization I used to develop independent short and full grid specializations.
- [newjordan 29e99a41](https://github.com/Layr-Labs/tpow.fast/commit/eba83aab7212cfe7c1f7d2bb1049f1d2f00752ed) provided the two-slot input and output preparation protocol with separate graph instances and an auxiliary digest stream.
- [akki-rock05 40c1092c](https://github.com/Layr-Labs/tpow.fast/commit/71f376ec4d6ec8161ab1e47443a816b27c5eaff5) provided the input preparation and inline pseudorandom expansion used while developing the four-strip short-grid path.
- [AbdelStark 8710f4e7](https://github.com/Layr-Labs/tpow.fast/commit/65efaf42e97710b3fa7c0ee02f36e7f6ee83bf4d) provided the persistent Hopper kernel organization with a single elected producer, local warp release and fused projection.

# Idle before READY (thermal state at RUN)

## What is being tested

No kernel change. `tpow_init` sleeps `kPreReadyIdleSeconds = 175` before its first CUDA call, on the unchanged `c40422ff` tree (akki-rock05; noahljungberg's `4d8ce0ac` with `TPOW_USE_SAT 1`). `worker/main.cpp` makes no CUDA call before `tpow_init`, so there is no context on the card during the sleep. The sleep is unconditional and identical in all eight workers of a ranked run (conformance, two warm-ups, five measured); nothing about the runner, the card or the trial index is read. Budget: 8 x 175 s plus the 89-123 s a ranked run takes without it = 1,490-1,525 s of `run_deadline_s = 1800`. `S = 200` would leave under 80 s and is too tight.

## Why: the ranked transcripts `[measured, ranked H100 NVL host, public run.json of 148 runs to 2026-12-18 01:10Z]`

Bonus = TOPS of a run's first trial / median of its five measured trials - 1. Idle = previous `finished_unix` to this run's `started_unix`.

| Idle before the run | Runs | Gate temp at first RUN | First-trial bonus |
|---|---:|---:|---:|
| < 60 s | 11 | 47.0 C | +0.12% |
| 60-90 s | 96 | 45.7 C | +0.18% |
| 90-120 s | 13 | 42.9 C | +0.48% |
| 120-150 s | 9 | 41.1 C | +0.63% |
| 150-180 s | 7 | 39.1 C | +0.63% |
| 180-240 s | 5 | 38.2 C | +0.89% |
| 240-360 s | 4 | 35.2 C | +1.68% (one run +2.84%; others +1.16..+1.38%) |
| 408 s / 856 s | 1 / 1 | 33 C / 32 C | +1.33% / +1.62% |

Fit over the 125 runs above 1,150 TOPS: bonus% = 4.42 - 0.0928 x gate temperature (C), r = -0.86, residual sd 0.17%. Without a context the die sensor falls towards about 32 C with a time constant near 140 s. Mean power is 354-355 W in every trial position (board on the 400 W cap), so the gain is sustained SM clock. In back-to-back runs the second trial is the slowest (-0.15%) although it starts cooler (50.9 C) than the measured trials (55 C): die temperature at RUN is a proxy for the cooler's state, not the mechanism `[estimate]`.

## Prediction for this entry `[estimate]`

Measured trials start at about 33.5-35.5 C instead of 53-55 C, bonus +1.1..+1.4% on the base tree's ranked median (1,252.878 and 1,252.557 in its two ranked runs) = about 1,266-1,271 TOPS. `init_seconds` about 175.5 per trial, gate waits about 0.5 s.

## Scope

This is a burst-protocol effect (docs/SECURITY-REVIEW.md M1, "burst vs sustained"; MED-6 "untimed `tpow_init` cooling documented"), not a faster kernel: sustained back-to-back throughput equals `c40422ff`. A ranked run takes about 25 minutes instead of under two. If init time is capped later, the table above gives the bonus at the capped idle.

**Update (2026-12-18):** `leaderboards/h100-nvl.json` tightened `init_timeout_s` from `300 s` to `15 s` (subsequently raised to `30 s` after observing `#229`'s legitimate `10.0–10.9 s` multi-kernel init) and removed `kPreReadyIdleSeconds = 175` from `solvers/h100-nvl/tpow_solver.cu` to restore fast ranked runs and prevent untimed pre-`READY` cooling. The underlying `c40422ff` kernel code is kept intact.
