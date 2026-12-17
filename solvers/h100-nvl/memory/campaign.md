# H100 NVL experiments beginning 2026-12-17

These are development measurements. The published starting points were dadon at `bff28c9` (base) and akki-rock05 at `5aab590` (base2). Each comparison used one GPU and independent harness seeds. Compare controls from the same allocation. Both H100 models ran under a power limit, and even two boards of the same model differed.

## Commands and checks

All builds used CUDA 13.4.92, the pinned CUTLASS tree and the repository build sandbox. The binary tag is the second column of the data table. The first build used `TPOW_BUILD_SANDBOX=auto`, which selected the sandbox. Later builds required it. Each test used bubblewrap and seccomp. Use the run label as `$dest`, the binary tag as `$bin`, and the option list from the Mode column as `"$@"`.

~~~bash
TPOW_BUILD_SANDBOX=required tools/build-solver.sh solvers/h100-nvl sm_90a "build/$bin"
./target/release/tpow-bench --leaderboard "leaderboards/$track.json" --solver "$PWD/build/$bin" --out-dir "results/$dest" "$@"
~~~

| Mode | Track | Options | Trials and checks |
|---|---|---|---|
| F | local-gpu | `--units 8192 --warmup 0 --trials 1 --audit 64` | Smoke check only. Padding and clocks dominate. |
| D1, D2, D3 | local-gpu | `--units 4194304 --warmup 0 --trials N --audit 128` | N equals the suffix. These runs use development overrides. |
| L | local-gpu | None | 262,144 units, 1 warm-up and 3 measured trials. |
| N | h100-nvl | None | 4,194,304 units, 2 warm-ups and 5 measured trials on a development NVL. |

Every successful row passed the 512 conformance checks and all CPU audits, including endpoints. Each row summarizes the full score and trial reports. Peak uses 1,979 TOPS on S (NVIDIA H100 80GB HBM3 SXM, 700 W, driver 580.196.07) and 1,670.5 on V (NVIDIA H100 NVL, 400 W, driver 595.91.07). Temperature and CPU are maxima. MHz and W are measured medians. Mask is the bitwise OR of throttle reasons across trials. Only N applies the pre-trial temperature gate.

Nsight Compute reported `ERR_NVGPUCTRPERM` on the SXM. Nsight Systems ran against a separate random input with 101,376 units using `nsys profile --sample=none --cpuctxsw=none --trace=cuda --force-overwrite=true -o "$T/results/$bin" "build/$bin"`. The worker received the normal v1 parameters and a RUN line starting at unit 518354352537. Kernel times include initialization. Main and side grids overlap, so their times must not be added. In base2 the medians for the main hidden kernel, fused final layer, embed and bundled digest were 3,914, 4,007, 307 and 108 microseconds. A separate local timing build of base2 recorded 50,772 cycles per non-head tile on average in the main grid, including timestamp overhead. Most of the time outside the matrix instructions occurred around the tile boundary. That instrumentation was removed.

## Experiments

| Binary | Change or test | Verdict |
|---|---|---|
| base | Promoted 192 by 256 cluster kernel at bff28c9. | Control. Two full-length NVL trials scored 1200.058 together. |
| a1 | Use 4 by 4 main clusters for more weight multicast. | Reverted. Extra sharing cost more on both devices. |
| b1, b2, b2a, b2b, b3 | Move TMA to a producer warp or warpgroup. Test register redistribution and explicit residency bounds. | Dead end. PTXAS C7602 required at least 154 registers under a 128-register target. One intermediate build also needed an architecture guard. |
| c1 | Move TMA issue between WGMMA commit and wait. | Reverted. Throughput fell despite higher clocks. |
| d1, d2, d3 | Four K128 stages with one group outstanding. Compare static unrolling and explicit register fences. | Reverted. C7519 serialization in d1, stack traffic in d2. d3 avoided both but was still slower. |
| e1 | Remove the accumulator offset to save initialization. | Reverted. SM frequency fell and throughput dropped. |
| f1, f2 | Apply W5 to quantized fragments in registers and gather or scatter through cluster shared memory. | Reverted. f1 main final layer took 4324 microseconds versus 3922 on the side. The two grids must finish together. |
| f3, f4 | Accumulate the head privately across consecutive column tiles for eight or four main partial planes. | Reverted. The final reduction fell from 71 to 36 microseconds but the fused layer lost the saving. |
| g1 | Use ordered named barriers for the three consumer groups. | Inconclusive. Difference within noise. |
| h1 | Shift X to unsigned bytes and compensate with per-channel weight sums. | Inconclusive. No clock gain on SXM. |
| i1a | Keep two layers in one kernel with a cluster scratch area in L2. | Reverted. Stack use rose to 24–48 bytes per thread. |
| i2 | Use one activation pitch, one map for paired weights and write-back stores to remove i1a spills. | Reverted. No spills but lower clocks and throughput. |
| j1 | Align K panels across clusters to shrink the live weight set. | Inconclusive. No measurable clock improvement. |
| k1, k2 | Try a three-group input layer, then reduce the one-group tile width from 256 to 128. | Reverted. k1 took 401 microseconds. k2 reduced 350 to 318 microseconds, then base2 reached 307. |
| l1 | Keep a full K256 group in flight and issue TMA after releasing the previous slot. | Reverted. Large throughput loss at higher clock. |
| base2 | Promoted fused RS projection, multicast input layer and CUDA graphs at 5aab590. | Control for subsequent changes. |
| p1, p2 | Split the last K step into two N128 groups to retire the first output early. Peel the final step in p2. | Reverted. PTXAS C7511 serialized instructions even without spills. |
| q1 | Retain two alternating main bias vectors in shared memory and drop the corresponding handoff barrier. | Inconclusive. Small difference within noise. |
| q2 | Prepack bias pairs during model generation. | Reverted. Disassembly changed 32 LDS.64 instructions to 16 LDS.128 without a speedup. |
| r1 | Move offset addition from initialization to the first prefetch after the initial K256 block. | Reverted. No clock or score advantage over the original. |
| i3 | Reduce the activation grid to 49.5 MiB while retaining the same digest batch size through graphs. | Reverted. Improved frequency failed to cover the shorter grid lifetimes. |
| s1 | Let three warpgroups share one retired operand slab for W5. | Inconclusive. Fewer copies but the kernel median stayed near 4 milliseconds. |
| t1 | Align weight bands and let each cluster finish one row group before taking the next. | Reverted. Lower frequency and throughput. |
| u1 | Launch 112, 8 and 12 blocks to use one more eight-block multicast group. | Reverted. Occupancy supported it but the extra stream brought no gain. |
| w1 | Enable the saturating integer instruction variant. The prefix bound prevents saturation for every input. | Inconclusive. No clear energy advantage. |
| v1 | Align all three warpgroup issue windows at every K stage to test weight reuse. | Reverted. Extra synchronization left tensor cores idle. |
| v2 | Order two consumers at the last K step only, letting one start the epilogue early. | Separate instrumented means fell from 50,772 to 50,671 cycles on the main hidden layers and 51,521 to 51,198 on the final layer. Kept for combined testing. |
| i4 | Fuse just the first two layers on the main grid. Split cluster arrivals from waits to prefetch the first available half of the intermediate. | Reverted. The main fused kernel averaged 7,786 microseconds against 3,772 for the standalone inner layer in the same trace. |
| v3 | Let the earlier group enqueue its last two matrix steps before draining. Retain the other groups' prefetch schedule. | Inconclusive. Within 0.4% of its control. |
| v4 | Extend the early dispatch from two to four stages. | Reverted. PTXAS C7517 and C7511, worse score. |
| x1 | Combine v2 with s1 and let the earlier warpgroup supply the shared W5 fragment. | Shortlist. The first paired measurement gained 0.52% on SXM. |
| g2 | Perform shared-memory descriptor arithmetic in 16-byte units and keep the high word fixed. | Shortlist. The main inner kernel shrank from 1,512 to 1,448 static instructions in disassembly. |
| g3 | Use unsigned local tile, lane and panel indices to avoid signed quotient corrections. | Shortlist. Disassembly shrank from 1,512 to 1,416 instructions. External counters remain 64-bit. |
| g4 | Mask the 14-bit starting address in g2. | Reverted. Two kernels needed 8 bytes of stack per thread. |
| x2 | Apply g2 to x1. | Inconclusive. No advantage over x1 in initial controls. |
| t2 | Alternate groups of four activation producers by pipeline slot. | Inconclusive. Difference within noise. |
| t3 | Use all eight producers on every stage, with two slices each on the portable path. Credit the published design in 5ba33ebf. | Shortlist for combined tests. |
| x3 | Combine t3 with x1. Check arbitrary high offsets and incomplete grids against the CPU directly. | All 324 sampled digests passed across seven positive lengths. Below 1% in the initial bracketing runs. |
| g5 | Unroll two steps at a time with the simplified descriptors from g2. | Inconclusive. Difference within noise. |
| y1 | Use normal eviction for TMA activation loads to encourage local reuse. | Reverted. Lower frequency. |
| x4 | Apply the unsigned indexing from g3 to x1. | Shortlist. Initial SXM comparison gained 0.65%. |
| h2 | Shift W to unsigned in layers 2 through 4. Accumulate exact row sums with DP4A and atomics in the preceding layers to compensate. | Reverted. Higher clocks did not cover the extra work. |
| y2 | Change both activation producers and consumers to contiguous 64-byte panels. | Reverted. 346 of 512 conformance digests differed. The head reused parts of a split panel before all groups had retired it. |
| y3 | Insert a CTA barrier at the final K step of the fused head in y2. | Reverted. Passed every check but slower than the 128-byte layout. |
| y4 | Distribute the split panels from y3 among all eight senders as in t3. | Reverted. No improvement. |
| r2 | Reset accumulator words as they die during the quantization loop. | Dead end. PTXAS used 512–528 bytes of stack per thread. The short check passed at 29.868 TOPS. Stopped the long run. |
| x5 | Apply both g2 and g3 to x1 for 1,368 static instructions in the main inner kernel. | Inconclusive. Repeated with bracketed controls after an initial gain of 0.70% on SXM. |
| v5 | Issue the second K transfer from the early group after its first WGMMA commit in v2. | Reverted. Lower throughput. |
| z1 | Predicate shared address mapping and remote arrival to reduce divergent branches. | Inconclusive. Difference within noise. |
| x6 | Keep the alternating bias vectors from q1 in x5. | Shortlist. Initial paired comparison gained 0.63% on SXM. |
| z2 | Collect the three consumer completions with one named barrier before multicasting release. | Dead end. A fast group can signal twice before the slowest group. Stopped the stalled conformance check. |
| z3 | Use a different barrier for each pipeline slot. Only one warp signals all peers after three local completions. | Shortlist. The first pair gained 0.27%. Random audits passed. |
| x7 | Combine z3 and x6. | Shortlist. Gain of 0.84% in the initial comparison, about 0.4% on the repeat. Seven further edge runs passed all 324 CPU checks. |
| x8 | Apply eight senders as in t3 to x7. | Inconclusive. Initial gain of 0.69% over the control. |
| x9 | Recheck r1 with the reduced message count of x7. | Reverted. No additional gain. |
| y5 | Promote adjacent input transfers to 256-byte L2 transactions. | Inconclusive. Difference within noise. |
| g6 | Fully unroll the sixteen K steps of x7. | Reverted. 3,072 static instructions, 8–80 bytes of stack per thread and a lower score. |
| z4 | Split the two independent TMA loads across two warps of the first group. | Reverted. No improvement. |
| g7 | Peel two steps at each end of the K loop and unroll the rest in pairs. | Dead end. 512 stack bytes per thread. Stopped after the short check. |
| v6 | Queue group 2's last multiply before the producer's penultimate multiply. | Reverted. Slower despite higher frequency. |
| v7 | Issue half of the producer's penultimate step before the wait. | Dead end. Conformance stalled, so the test was stopped. |
| v8 | Commit the half-step before waiting in v7. | Dead end. Stalled in conformance with this ordering too. |
| r3 | Carry a separate next-tile accumulator initializer through quantization on x6. | Shortlist. No stack use. 16 of 128 initialization instructions moved before the final store. The first pair gained 0.80%. |
| x10 | Combine r3 with z3. | Inconclusive. Initial gain of 0.68% over the control. |
| r4 | Try to initialize 96 words while the register projection is running in r3. | Inconclusive. No advantage over r3. |
| k3 | Assign two non-clustered blocks per 192-row input tile. Each retains eight immutable weight panels and reuses a double-buffered activation across eight column tiles. This follows the resident-operand idea in 6001b3ad-c5fe-496e-a150-f3ccfbe0ec8a with independent CTAs. | Shortlist. The median input kernel took 292 microseconds in Nsight Systems. Positive first pairing, 0.38%, needs repetition. |
| x11 | Combine k3 and x7. | Shortlist. The three-trial result was 0.56% above the mean of the two controls. The 324 extra CPU checks passed. |
| y6 | Each group reuses only its own pair of retired 4 KiB panels. This allows coalesced 64-byte activation stores without y3's extra barrier. | Reverted. Correct but slower. |
| z6 | Fence accumulator registers once around the uniform sequence of same-shape multiplies. | Dead end. The compiler inserted 32 waits in the unrolled loop body, compared to 4 previously. Large slowdown. |
| p3 | Use two distinct N128 sets of accumulator registers for the full loop. Start the first half of the epilogue ahead of the second drain. | Dead end. C7514 serialization and 48–64 bytes of stack. About 8% slower than the control. |
| a2 | Retry four-by-four multicast with z3's single remote release set. | Reverted. Fewer requests still didn't improve throughput. |
| q3 | Load the first eight bias words before draining the last matrix group. | Shortlist. Disassembly confirmed the intended placement and no stack use. |
| i5 | Halve x11 to 64 tiles per block while keeping the host bundle size. | Inconclusive. Initial gain of 0.62% over base2. No clear incremental improvement. |
| q4 | Extend the preload in q3 to sixteen bias words. | Inconclusive. Correct with no stack. No advantage over q3. |
| w2 | Swizzle W1 through W4 during PRG generation so the pipeline can use contiguous 32 KiB bulk multicast without decoding a tensor map each time. | Inconclusive. Correct. Initial gain of 0.19%. |
| w3 | Store the hidden activations in SW128 order too. Use contiguous bulk multicast for both operands. | Shortlist. Initial gain of 0.38%, with fewer kernel arguments. |
| x12 | Apply both swizzles and linear transfers to x7. | Shortlist. Initial gain of 0.99%. Passed 324 additional checks. |
| x13 | Use resident weights and the SW128 output permutation together on x12. | Shortlist. The first pair gained 1.10%. A second allocation with alternating controls measured 0.81% across four trials each. Full local run and all 324 edge checks passed. |
| m1 | Multiply W by the transpose of X in the first three hidden layers using four warpgroups. Each lane needs only two biases. Write paired channel bytes directly and adapt the subsequent weight generation. | Reverted. Correct but slow with 24–56 bytes of stack per thread. |
| m2 | Use STSM transpose and TMA stores in each group's two retired weight regions in m1. | Reverted. Faster output but still 32–56 bytes of stack. |
| x14 | Preload eight bias words in x13 as in q3. | Replaced by x15. The first pair gained 1.02%. |
| m3 | Use the bounded unsigned indices of g3 on m2. | Reverted. Did not fix the spills. |
| x15 | Replace the shorthand bar instructions with barrier.sync and barrier.arrive for all named, partial-block barriers. | Kept for correctness. See the PTX ISA section on barrier and its aligned shorthand. The measured gain on alternating controls was 0.81% and all 324 extra CPU checks passed. |
| m4 | Use the compact descriptors in m3 with a two-step loop unroll. | Inconclusive. Zero stack, 122 registers. Still just below the control. |
| x16 | Apply the eight activation producer schedule from 5ba33ebf to x15. Send a uniform 6 KiB from each main block. | Shortlist. The 4 versus 4 comparison gained 0.84%. All 324 additional checks passed. |
| x17 | Combine r3 and the bias preload in x15. | Shortlist. The 4 versus 4 comparison gained 0.83%. Full local and additional checks passed. |
| x18 | Combine the eight activation producers from x16 and the accumulator carry in x17. | Shortlist. The 4 versus 4 comparison gained 0.87%. Separate diagnostics measured 50,601 main cycles for regular tiles and 51,291 for the head. |
| s2 | Coalesce four independent 2 KiB bulk reductions into one 8 KiB reduction per group by synchronizing after the fragment stores. | Shortlist. Initial paired comparison gained 1.14%. The group now issues a single bulk read. |
| s3 | After that bulk read only the issuer warp sends the local or remote release. Remove the redundant second group barrier. | Shortlist. The 4 versus 4 comparison gained 1.025%. All 324 edge checks passed. |
| s4 | Pass ScaleOut zero to the first RS projection instruction. | Kept for testing. The disassembly uses RZ at the first multiply. The main head shrank by 16 instructions. |
| s5 | Skip the L1 prefetch when a bulk transfer loads the shared W5 panel. | Inconclusive. No clear incremental increase. |
| r5 | Initialize four offset words at a time with an explicit constant-space load. | Inconclusive. The compiler did not retain the 32 LDC.128 instructions as written. Check the generated code before using it. |
| prod1 | Clean up s4 and initialize only the single shared W5 barrier. | Candidate. No stack in any of the six hidden kernels. Full local benchmark and 324 additional checks passed. The alternate-control comparison gained 0.91%. |
| port1 | Force prod1 to use the 8-block fallback. Each activation producer sends two 6 KiB slices. | Test only. Passed 512 KATs, 66 audits and all 324 additional comparisons. |
| r6 | Spread the initializer across 32 distinct constant locations. | Reverted. The main kernel contained 87 ULDCs and zero LDC.128, and was slower than r5. |
| v9 | Allow group 2 to queue the last two stages on top of prod1 with slot-specific releases. | Inconclusive. Correct at all 324 extra samples. No clear incremental gain. |
| r7 | Use the last 16 shared bytes as a source of repeated four-word vector loads. | Reverted. Retained all 32 LDS.128 instructions but lost throughput. |
| t5 | Elect a single issuer in the first warp for both bulk transfers and bias. The first disassembly of prod1 showed an election loop for each request. | Kept. The main kernel dropped from 11 ELECT instructions and 11 BRA.U loops to one ELECT and zero such loops. Its instruction count dropped from 1,584 to 1,504. Full defaults and 324 additional checks passed. The second comparison across four trials each gained 1.21%. |
| bl1 | Adapt the blocked activation layout in the public note for 7e634061. Store all 32 panels for each 192-row tile in one 768 KiB extent. | Reverted. Passed all checks including 324 extra comparisons but had no clear advantage on SXM. |
| bl2 | Try 384-row blocks as in 7e634061. | Reverted. Initial paired test was slower than the 192-row grouping. |
| j2 | Implement the two-slot reuse traversal from abbde692 and 7e634061 on t5. Keep X on a horizontal move and W at a turn. In the projection always reload the overwritten half of X. | Reverted. All schedule and digest checks passed but throughput fell below the promoted control. |
| port5 | Force the eight-block fallback on t5. | Test only. Passed all 512 public vectors, 66 audits and all 324 extra CPU checks with the elected producer. |

## Measurements

| Run | Binary | UTC | GPU | Mode | TOPS | Peak % | Spread % | MHz | W | °C | Mask | CPU |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| base | base | 12-17 1731 | S | L | 1618.785 | 81.80 | 0.643 | 1864.5 | 330.4 | 50 | 0x4 | 0.0000 |
| a1-fast | a1 | 12-17 1732 | S | F | 1117.996 | 56.49 | 0.000 | 1937.5 | 140.0 | 42 | 0x4 | 0.0000 |
| base-sxm | base | 12-17 1732 | S | D2 | 1582.944 | 79.99 | 0.306 | 1606.9 | 640.9 | 56 | 0x4 | 0.0052 |
| a1-sxm | a1 | 12-17 1733 | S | D2 | 1576.824 | 79.68 | 0.130 | 1598.9 | 641.3 | 60 | 0x4 | 0.0070 |
| base-sxm2 | base | 12-17 1733 | S | D1 | 1577.578 | 79.72 | 0.000 | 1622.9 | 621.2 | 60 | 0x4 | 0.0070 |
| c1-fast | c1 | 12-17 1736 | S | F | 857.174 | 43.31 | 0.000 | 1973.6 | 184.5 | 42 | 0x4 | 0.0000 |
| c1-sxm | c1 | 12-17 1736 | S | D2 | 1317.938 | 66.60 | 0.201 | 1755.2 | 652.2 | 58 | 0x4 | 0.0058 |
| base-c1 | base | 12-17 1736 | S | D1 | 1578.825 | 79.78 | 0.000 | 1605.0 | 645.2 | 59 | 0x4 | 0.0070 |
| d1-fast | d1 | 12-17 1737 | S | F | 988.248 | 49.94 | 0.000 | 1973.6 | 178.6 | 43 | 0x4 | 0.0000 |
| d1-sxm | d1 | 12-17 1737 | S | D2 | 1423.089 | 71.91 | 0.178 | 1677.1 | 647.7 | 59 | 0x4 | 0.0063 |
| base-d1 | base | 12-17 1737 | S | D1 | 1577.909 | 79.73 | 0.000 | 1603.8 | 640.4 | 60 | 0x4 | 0.0070 |
| d2-fast | d2 | 12-17 1738 | S | F | 1110.941 | 56.14 | 0.000 | 1947.5 | 158.8 | 39 | 0x4 | 0.0000 |
| d2-sxm | d2 | 12-17 1738 | S | D2 | 1556.499 | 78.65 | 0.225 | 1605.5 | 644.1 | 52 | 0x4 | 0.0052 |
| base-d2 | base | 12-17 1738 | S | D1 | 1587.111 | 80.20 | 0.000 | 1614.5 | 643.9 | 54 | 0x4 | 0.0070 |
| e1-fast | e1 | 12-17 1739 | S | F | 1102.721 | 55.72 | 0.000 | 1970.0 | 145.7 | 34 | 0x4 | 0.0000 |
| e1-sxm | e1 | 12-17 1739 | S | D2 | 1550.563 | 78.35 | 0.097 | 1581.2 | 644.4 | 56 | 0x4 | 0.0068 |
| base-e1 | base | 12-17 1739 | S | D1 | 1581.951 | 79.94 | 0.000 | 1604.8 | 641.9 | 57 | 0x4 | 0.0070 |
| f1-fast | f1 | 12-17 1743 | S | F | 1125.046 | 56.85 | 0.000 | 1968.8 | 164.6 | 35 | 0x4 | 0.0000 |
| f1-sxm | f1 | 12-17 1743 | S | D2 | 1607.741 | 81.24 | 0.366 | 1661.8 | 638.6 | 52 | 0x4 | 0.0071 |
| base-f1 | base | 12-17 1743 | S | D1 | 1612.063 | 81.46 | 0.000 | 1635.0 | 641.7 | 54 | 0x4 | 0.0071 |
| base-f1b | base | 12-17 1744 | S | D2 | 1579.150 | 79.80 | 0.011 | 1606.2 | 643.0 | 60 | 0x4 | 0.0070 |
| f1-sxm2 | f1 | 12-17 1744 | S | D2 | 1573.408 | 79.51 | 0.187 | 1624.6 | 640.6 | 63 | 0x4 | 0.0070 |
| base-f1c | base | 12-17 1745 | S | D1 | 1581.771 | 79.93 | 0.000 | 1608.0 | 641.3 | 63 | 0x4 | 0.0052 |
| f2-fast | f2 | 12-17 1745 | S | F | 1126.135 | 56.90 | 0.000 | 1947.5 | 157.0 | 49 | 0x4 | 0.0000 |
| f2-sxm | f2 | 12-17 1745 | S | D2 | 1570.832 | 79.38 | 0.102 | 1620.1 | 643.1 | 60 | 0x4 | 0.0069 |
| base-f2 | base | 12-17 1746 | S | D1 | 1583.312 | 80.01 | 0.000 | 1605.5 | 642.8 | 61 | 0x4 | 0.0070 |
| g1-fast | g1 | 12-17 1746 | S | F | 1131.105 | 57.16 | 0.000 | 1967.1 | 168.3 | 48 | 0x4 | 0.0000 |
| g1-sxm | g1 | 12-17 1746 | S | D2 | 1578.673 | 79.77 | 0.036 | 1604.6 | 641.4 | 61 | 0x4 | 0.0052 |
| base-g1 | base | 12-17 1746 | S | D1 | 1575.854 | 79.63 | 0.000 | 1601.2 | 640.4 | 61 | 0x4 | 0.0052 |
| h1-fast | h1 | 12-17 1747 | S | F | 1054.025 | 53.26 | 0.000 | 1940.0 | 142.8 | 38 | 0x4 | 0.0000 |
| h1-sxm | h1 | 12-17 1747 | S | D2 | 1577.708 | 79.72 | 0.185 | 1602.3 | 641.8 | 58 | 0x4 | 0.0070 |
| base-h1 | base | 12-17 1748 | S | D1 | 1578.860 | 79.78 | 0.000 | 1600.8 | 641.4 | 59 | 0x4 | 0.0052 |
| i1a-fast | i1a | 12-17 1749 | S | F | 1065.166 | 53.82 | 0.000 | 1952.5 | 179.3 | 38 | 0x4 | 0.0000 |
| i1a-sxm | i1a | 12-17 1749 | S | D2 | 1484.326 | 75.00 | 0.274 | 1590.0 | 646.7 | 52 | 0x4 | 0.0065 |
| base-i1a | base | 12-17 1750 | S | D1 | 1609.491 | 81.33 | 0.000 | 1640.2 | 630.2 | 55 | 0x4 | 0.0071 |
| j1-fast | j1 | 12-17 1750 | S | F | 1111.569 | 56.17 | 0.000 | 1950.0 | 150.7 | 44 | 0x4 | 0.0000 |
| j1-sxm | j1 | 12-17 1750 | S | D2 | 1612.082 | 81.46 | 0.128 | 1636.4 | 641.3 | 55 | 0x4 | 0.0071 |
| base-j1 | base | 12-17 1751 | S | D1 | 1608.284 | 81.27 | 0.000 | 1637.4 | 640.0 | 56 | 0x4 | 0.0053 |
| k1-fast | k1 | 12-17 1752 | S | F | 1117.040 | 56.44 | 0.000 | 1957.5 | 144.5 | 41 | 0x4 | 0.0000 |
| k1-sxm | k1 | 12-17 1752 | S | D2 | 1576.539 | 79.66 | 0.123 | 1605.8 | 643.0 | 60 | 0x4 | 0.0070 |
| base-k1 | base | 12-17 1753 | S | D1 | 1575.552 | 79.61 | 0.000 | 1603.4 | 642.7 | 61 | 0x4 | 0.0070 |
| k2-fast | k2 | 12-17 1754 | S | F | 1130.832 | 57.14 | 0.000 | 1937.5 | 143.6 | 39 | 0x4 | 0.0000 |
| k2-sxm | k2 | 12-17 1754 | S | D2 | 1582.967 | 79.99 | 0.248 | 1606.9 | 640.4 | 58 | 0x4 | 0.0070 |
| base-k2 | base | 12-17 1754 | S | D1 | 1577.929 | 79.73 | 0.000 | 1597.0 | 636.4 | 59 | 0x4 | 0.0052 |
| nvl-base | base | 12-17 1755 | V | D2 | 1200.058 | 71.84 | 0.178 | 1305.1 | 375.7 | 61 | 0x4 | 0.0132 |
| f3-fast | f3 | 12-17 1755 | S | F | 1109.761 | 56.08 | 0.000 | 1942.5 | 154.3 | 40 | 0x4 | 0.0000 |
| f3-sxm | f3 | 12-17 1755 | S | D2 | 1580.719 | 79.87 | 0.172 | 1601.2 | 637.9 | 58 | 0x4 | 0.0070 |
| nvl-f1 | f1 | 12-17 1755 | V | D2 | 1191.757 | 71.34 | 0.095 | 1327.4 | 374.6 | 61 | 0x4 | 0.0145 |
| base-f3 | base | 12-17 1755 | S | D1 | 1579.062 | 79.79 | 0.000 | 1601.7 | 644.0 | 60 | 0x4 | 0.0052 |
| nvl-base2 | base | 12-17 1755 | V | D1 | 1199.062 | 71.78 | 0.000 | 1307.0 | 375.6 | 61 | 0x4 | 0.0132 |
| nvl-a1 | a1 | 12-17 1756 | V | D2 | 1192.650 | 71.39 | 0.214 | 1296.5 | 374.6 | 61 | 0x4 | 0.0145 |
| nvl-base3 | base | 12-17 1756 | V | D1 | 1198.662 | 71.75 | 0.000 | 1308.0 | 375.8 | 61 | 0x4 | 0.0146 |
| f4-fast | f4 | 12-17 1759 | S | F | 1132.973 | 57.25 | 0.000 | 1970.0 | 145.7 | 37 | 0x4 | 0.0000 |
| f4-sxm | f4 | 12-17 1759 | S | D2 | 1576.216 | 79.65 | 0.316 | 1590.5 | 643.7 | 56 | 0x4 | 0.0070 |
| base-f4 | base | 12-17 1800 | S | D1 | 1579.510 | 79.81 | 0.000 | 1601.0 | 648.7 | 58 | 0x4 | 0.0052 |
| d3-fast | d3 | 12-17 1802 | S | F | 1115.511 | 56.37 | 0.000 | 1962.5 | 146.3 | 44 | 0x4 | 0.0000 |
| d3-sxm | d3 | 12-17 1802 | S | D2 | 1568.376 | 79.25 | 0.229 | 1595.2 | 644.4 | 57 | 0x4 | 0.0069 |
| base-d3 | base | 12-17 1802 | S | D1 | 1580.010 | 79.84 | 0.000 | 1602.9 | 639.9 | 59 | 0x4 | 0.0052 |
| i2-fast | i2 | 12-17 1803 | S | F | 1053.780 | 53.25 | 0.000 | 1962.9 | 164.3 | 38 | 0x4 | 0.0000 |
| i2-sxm | i2 | 12-17 1804 | S | D2 | 1464.177 | 73.99 | 0.172 | 1562.4 | 646.1 | 56 | 0x4 | 0.0065 |
| base-i2 | base | 12-17 1804 | S | D1 | 1579.436 | 79.81 | 0.000 | 1601.5 | 641.5 | 59 | 0x4 | 0.0070 |
| l1-fast | l1 | 12-17 1805 | S | F | 777.093 | 39.27 | 0.000 | 1980.0 | 175.0 | 41 | 0x0 | 0.0000 |
| l1-sxm | l1 | 12-17 1805 | S | D2 | 1206.551 | 60.97 | 0.203 | 1796.4 | 653.5 | 59 | 0x4 | 0.0067 |
| base-l1 | base | 12-17 1805 | S | D1 | 1578.089 | 79.74 | 0.000 | 1600.8 | 643.0 | 60 | 0x4 | 0.0070 |
| base2-fast | base2 | 12-17 1806 | S | F | 1134.064 | 57.30 | 0.000 | 1962.9 | 187.0 | 47 | 0x4 | 0.0000 |
| base2 | base2 | 12-17 1806 | S | L | 1645.133 | 83.13 | 0.305 | 1863.0 | 334.2 | 54 | 0x4 | 0.0291 |
| base2-sxm | base2 | 12-17 1806 | S | D2 | 1604.020 | 81.05 | 0.228 | 1606.8 | 643.8 | 59 | 0x4 | 0.0053 |
| base-base2 | base | 12-17 1806 | S | D1 | 1576.512 | 79.66 | 0.000 | 1606.6 | 642.2 | 60 | 0x4 | 0.0070 |
| p1-fast | p1 | 12-17 1809 | S | F | 1068.572 | 54.00 | 0.000 | 1942.5 | 180.7 | 39 | 0x4 | 0.0000 |
| p1-sxm | p1 | 12-17 1809 | S | D2 | 1573.723 | 79.52 | 0.310 | 1612.0 | 644.9 | 57 | 0x4 | 0.0052 |
| base2-p1 | base2 | 12-17 1810 | S | D1 | 1604.577 | 81.08 | 0.000 | 1611.4 | 636.0 | 58 | 0x4 | 0.0053 |
| p2-fast | p2 | 12-17 1810 | S | F | 1097.043 | 55.43 | 0.000 | 1954.3 | 186.2 | 46 | 0x4 | 0.0000 |
| p2-sxm | p2 | 12-17 1810 | S | D2 | 1554.487 | 78.55 | 0.085 | 1631.2 | 641.0 | 58 | 0x4 | 0.0069 |
| base2-p2 | base2 | 12-17 1811 | S | D1 | 1603.033 | 81.00 | 0.000 | 1603.3 | 644.5 | 60 | 0x4 | 0.0071 |
| q1-fast | q1 | 12-17 1812 | S | F | 1141.808 | 57.70 | 0.000 | 1940.0 | 186.7 | 43 | 0x4 | 0.0000 |
| q1-sxm | q1 | 12-17 1812 | S | D2 | 1607.007 | 81.20 | 0.217 | 1611.2 | 642.6 | 56 | 0x4 | 0.0053 |
| base2-q1 | base2 | 12-17 1813 | S | D1 | 1604.252 | 81.06 | 0.000 | 1607.9 | 644.5 | 58 | 0x4 | 0.0053 |
| q2-fast | q2 | 12-17 1814 | S | F | 1130.318 | 57.12 | 0.000 | 1940.0 | 186.9 | 43 | 0x4 | 0.0000 |
| q2-sxm | q2 | 12-17 1814 | S | D2 | 1602.719 | 80.99 | 0.167 | 1611.8 | 643.0 | 57 | 0x4 | 0.0071 |
| base2-q2 | base2 | 12-17 1814 | S | D1 | 1604.278 | 81.07 | 0.000 | 1604.0 | 644.3 | 59 | 0x4 | 0.0071 |
| r1-fast | r1 | 12-17 1814 | S | F | 1168.436 | 59.04 | 0.000 | 1965.0 | 180.8 | 33 | 0x4 | 0.0000 |
| r1-sxm | r1 | 12-17 1814 | S | D2 | 1636.545 | 82.70 | 0.175 | 1644.8 | 641.9 | 52 | 0x4 | 0.0072 |
| base2-r1 | base2 | 12-17 1815 | S | D1 | 1638.474 | 82.79 | 0.000 | 1637.5 | 644.9 | 54 | 0x4 | 0.0054 |
| i3-fast | i3 | 12-17 1816 | S | F | 1519.202 | 76.77 | 0.000 | 1937.5 | 148.2 | 36 | 0x4 | 0.0000 |
| i3-sxm | i3 | 12-17 1816 | S | D2 | 1569.928 | 79.33 | 0.170 | 1622.0 | 640.8 | 57 | 0x4 | 0.0069 |
| base2-i3 | base2 | 12-17 1817 | S | D1 | 1604.268 | 81.06 | 0.000 | 1608.8 | 643.8 | 59 | 0x4 | 0.0035 |
| s1-fast | s1 | 12-17 1817 | S | F | 1142.707 | 57.74 | 0.000 | 1962.5 | 192.8 | 47 | 0x4 | 0.0000 |
| s1-sxm | s1 | 12-17 1817 | S | D2 | 1606.987 | 81.20 | 0.259 | 1609.3 | 652.5 | 59 | 0x4 | 0.0071 |
| base2-s1 | base2 | 12-17 1818 | S | D1 | 1602.113 | 80.96 | 0.000 | 1606.0 | 645.4 | 60 | 0x4 | 0.0053 |
| t1-fast | t1 | 12-17 1819 | S | F | 1130.025 | 57.10 | 0.000 | 1969.3 | 205.3 | 46 | 0x4 | 0.0000 |
| t1-sxm | t1 | 12-17 1819 | S | D2 | 1586.983 | 80.19 | 0.322 | 1590.4 | 645.0 | 57 | 0x4 | 0.0053 |
| base2-t1 | base2 | 12-17 1819 | S | D1 | 1603.100 | 81.01 | 0.000 | 1608.6 | 635.3 | 59 | 0x4 | 0.0071 |
| u1-fast | u1 | 12-17 1820 | S | F | 1107.722 | 55.97 | 0.000 | 1967.5 | 202.1 | 45 | 0x4 | 0.0000 |
| u1-sxm | u1 | 12-17 1820 | S | D2 | 1604.290 | 81.07 | 0.251 | 1606.3 | 642.4 | 57 | 0x4 | 0.0053 |
| base2-u1 | base2 | 12-17 1821 | S | D1 | 1604.450 | 81.07 | 0.000 | 1612.4 | 643.5 | 59 | 0x4 | 0.0035 |
| w1-fast | w1 | 12-17 1822 | S | F | 1124.050 | 56.80 | 0.000 | 1935.0 | 187.5 | 39 | 0x4 | 0.0000 |
| w1-sxm | w1 | 12-17 1822 | S | D2 | 1605.700 | 81.14 | 0.210 | 1611.0 | 642.1 | 57 | 0x4 | 0.0053 |
| base2-w1 | base2 | 12-17 1822 | S | D1 | 1603.532 | 81.03 | 0.000 | 1605.2 | 644.9 | 59 | 0x4 | 0.0035 |
| v1-fast | v1 | 12-17 1823 | S | F | 891.066 | 45.03 | 0.000 | 1972.5 | 179.6 | 43 | 0x4 | 0.0000 |
| v1-sxm | v1 | 12-17 1823 | S | D2 | 1348.275 | 68.13 | 0.410 | 1754.9 | 651.4 | 59 | 0x4 | 0.0045 |
| base2-v1 | base2 | 12-17 1823 | S | D1 | 1599.419 | 80.82 | 0.000 | 1606.7 | 643.6 | 60 | 0x4 | 0.0053 |
| v2-fast | v2 | 12-17 1826 | S | F | 1146.661 | 57.94 | 0.000 | 1947.5 | 166.9 | 42 | 0x4 | 0.0000 |
| v2-sxm | v2 | 12-17 1826 | S | D2 | 1610.005 | 81.35 | 0.140 | 1611.5 | 641.4 | 56 | 0x4 | 0.0053 |
| base2-v2 | base2 | 12-17 1826 | S | D1 | 1604.531 | 81.08 | 0.000 | 1613.6 | 643.0 | 58 | 0x4 | 0.0053 |
| base2-v2b | base2 | 12-17 1827 | S | D1 | 1606.060 | 81.16 | 0.000 | 1609.0 | 643.2 | 55 | 0x4 | 0.0053 |
| v2-sxm2 | v2 | 12-17 1827 | S | D3 | 1606.000 | 81.15 | 0.425 | 1606.4 | 644.5 | 61 | 0x4 | 0.0071 |
| base2-v2c | base2 | 12-17 1827 | S | D2 | 1599.141 | 80.81 | 0.109 | 1599.2 | 644.7 | 62 | 0x4 | 0.0071 |
| i4-fast | i4 | 12-17 1828 | S | F | 1121.933 | 56.69 | 0.000 | 1939.3 | 161.5 | 38 | 0x4 | 0.0000 |
| i4-sxm | i4 | 12-17 1828 | S | D2 | 1610.723 | 81.39 | 0.217 | 1628.5 | 639.7 | 51 | 0x4 | 0.0071 |
| base2-i4 | base2 | 12-17 1829 | S | D1 | 1635.854 | 82.66 | 0.000 | 1641.0 | 637.2 | 54 | 0x4 | 0.0072 |
| v3-fast | v3 | 12-17 1829 | S | F | 1092.643 | 55.21 | 0.000 | 1937.5 | 163.2 | 39 | 0x4 | 0.0000 |
| v3-sxm | v3 | 12-17 1829 | S | D2 | 1642.313 | 82.99 | 0.261 | 1637.3 | 640.9 | 53 | 0x4 | 0.0054 |
| base2-v3 | base2 | 12-17 1830 | S | D1 | 1635.910 | 82.66 | 0.000 | 1636.5 | 638.9 | 55 | 0x4 | 0.0054 |
| v4-fast | v4 | 12-17 1831 | S | F | 1028.774 | 51.98 | 0.000 | 1945.0 | 173.1 | 39 | 0x4 | 0.0000 |
| v4-sxm | v4 | 12-17 1831 | S | D2 | 1606.808 | 81.19 | 0.218 | 1654.3 | 642.3 | 53 | 0x4 | 0.0036 |
| base2-v4 | base2 | 12-17 1831 | S | D1 | 1635.624 | 82.65 | 0.000 | 1635.2 | 641.6 | 54 | 0x4 | 0.0054 |
| x1-fast | x1 | 12-17 1832 | S | F | 1140.644 | 57.64 | 0.000 | 1940.0 | 172.7 | 37 | 0x4 | 0.0000 |
| x1-sxm | x1 | 12-17 1832 | S | D2 | 1641.781 | 82.96 | 0.382 | 1637.4 | 640.9 | 54 | 0x4 | 0.0054 |
| base2-x1 | base2 | 12-17 1832 | S | D1 | 1633.249 | 82.53 | 0.000 | 1641.3 | 636.7 | 56 | 0x4 | 0.0036 |
| g2-fast | g2 | 12-17 1833 | S | F | 1115.312 | 56.36 | 0.000 | 1956.4 | 166.9 | 38 | 0x4 | 0.0000 |
| g2-sxm | g2 | 12-17 1833 | S | D2 | 1638.112 | 82.77 | 0.256 | 1638.4 | 640.4 | 54 | 0x4 | 0.0072 |
| base2-g2 | base2 | 12-17 1833 | S | D1 | 1632.436 | 82.49 | 0.000 | 1636.9 | 640.5 | 56 | 0x4 | 0.0054 |
| g3-fast | g3 | 12-17 1834 | S | F | 1119.546 | 56.57 | 0.000 | 1955.0 | 178.9 | 43 | 0x4 | 0.0000 |
| g3-sxm | g3 | 12-17 1834 | S | D2 | 1635.774 | 82.66 | 0.319 | 1638.0 | 638.3 | 54 | 0x4 | 0.0072 |
| base2-g3 | base2 | 12-17 1834 | S | D1 | 1631.865 | 82.46 | 0.000 | 1636.2 | 637.9 | 56 | 0x4 | 0.0036 |
| g4-fast | g4 | 12-17 1834 | S | F | 1120.010 | 56.59 | 0.000 | 1943.6 | 170.4 | 43 | 0x4 | 0.0000 |
| g4-sxm | g4 | 12-17 1834 | S | D2 | 1617.889 | 81.75 | 0.294 | 1618.1 | 643.9 | 62 | 0x4 | 0.0072 |
| base2-g4 | base2 | 12-17 1835 | S | D1 | 1621.311 | 81.93 | 0.000 | 1624.8 | 643.0 | 63 | 0x4 | 0.0054 |
| x2-fast | x2 | 12-17 1835 | S | F | 1130.817 | 57.14 | 0.000 | 1965.0 | 179.4 | 36 | 0x4 | 0.0000 |
| x2-sxm | x2 | 12-17 1835 | S | D2 | 1643.467 | 83.05 | 0.298 | 1636.2 | 642.0 | 53 | 0x4 | 0.0072 |
| base2-x2 | base2 | 12-17 1836 | S | D1 | 1635.212 | 82.63 | 0.000 | 1640.1 | 643.8 | 55 | 0x4 | 0.0072 |
| t2-fast | t2 | 12-17 1836 | S | F | 1164.544 | 58.85 | 0.000 | 1962.5 | 180.2 | 39 | 0x4 | 0.0000 |
| t2-sxm | t2 | 12-17 1836 | S | D2 | 1635.260 | 82.63 | 0.225 | 1640.6 | 639.8 | 54 | 0x4 | 0.0054 |
| base2-t2 | base2 | 12-17 1837 | S | D1 | 1632.865 | 82.51 | 0.000 | 1631.6 | 640.0 | 56 | 0x4 | 0.0054 |
| t3-fast | t3 | 12-17 1837 | S | F | 1091.954 | 55.18 | 0.000 | 1972.5 | 168.9 | 39 | 0x4 | 0.0000 |
| t3-sxm | t3 | 12-17 1837 | S | D2 | 1640.066 | 82.87 | 0.300 | 1637.5 | 642.5 | 55 | 0x4 | 0.0054 |
| base2-t3 | base2 | 12-17 1838 | S | D1 | 1632.120 | 82.47 | 0.000 | 1630.6 | 643.2 | 56 | 0x4 | 0.0072 |
| x3-fast | x3 | 12-17 1838 | S | F | 1166.418 | 58.94 | 0.000 | 1972.5 | 184.5 | 41 | 0x4 | 0.0000 |
| base2-x3a | base2 | 12-17 1839 | S | D1 | 1638.780 | 82.81 | 0.000 | 1645.4 | 640.3 | 53 | 0x4 | 0.0036 |
| x3-sxm | x3 | 12-17 1839 | S | D3 | 1639.423 | 82.84 | 0.405 | 1628.7 | 641.1 | 58 | 0x4 | 0.0054 |
| base2-x3b | base2 | 12-17 1839 | S | D2 | 1628.473 | 82.29 | 0.186 | 1628.7 | 643.6 | 60 | 0x4 | 0.0054 |
| g5-fast | g5 | 12-17 1839 | S | F | 1147.510 | 57.98 | 0.000 | 1965.0 | 189.0 | 44 | 0x4 | 0.0000 |
| g5-sxm | g5 | 12-17 1839 | S | D2 | 1620.476 | 81.88 | 0.327 | 1619.9 | 644.3 | 59 | 0x4 | 0.0071 |
| base2-g5 | base2 | 12-17 1840 | S | D1 | 1616.990 | 81.71 | 0.000 | 1620.7 | 645.1 | 61 | 0x4 | 0.0071 |
| y1-fast | y1 | 12-17 1840 | S | F | 1085.676 | 54.86 | 0.000 | 1937.5 | 171.2 | 45 | 0x4 | 0.6135 |
| y1-sxm | y1 | 12-17 1840 | S | D2 | 1618.925 | 81.81 | 0.206 | 1618.9 | 642.5 | 56 | 0x4 | 0.0054 |
| base2-y1 | base2 | 12-17 1840 | S | D1 | 1629.957 | 82.36 | 0.000 | 1632.1 | 640.4 | 58 | 0x4 | 0.0054 |
| x4-fast | x4 | 12-17 1841 | S | F | 1164.952 | 58.87 | 0.000 | 1971.4 | 188.8 | 45 | 0x4 | 0.0000 |
| x4-sxm | x4 | 12-17 1841 | S | D2 | 1642.717 | 83.01 | 0.389 | 1633.2 | 641.4 | 55 | 0x4 | 0.0090 |
| base2-x4 | base2 | 12-17 1841 | S | D1 | 1632.131 | 82.47 | 0.000 | 1634.0 | 643.7 | 57 | 0x4 | 0.0054 |
| h2-fast | h2 | 12-17 1843 | S | F | 1134.446 | 57.32 | 0.000 | 1970.0 | 179.9 | 34 | 0x4 | 0.0000 |
| h2-sxm | h2 | 12-17 1843 | S | D2 | 1611.352 | 81.42 | 0.436 | 1644.9 | 644.7 | 52 | 0x4 | 0.0071 |
| base2-h2 | base2 | 12-17 1844 | S | D1 | 1636.342 | 82.69 | 0.000 | 1638.9 | 642.2 | 54 | 0x4 | 0.0072 |
| y3-fast | y3 | 12-17 1847 | S | F | 1058.947 | 53.51 | 0.000 | 1970.0 | 175.0 | 35 | 0x4 | 0.0000 |
| y3-sxm | y3 | 12-17 1847 | S | D2 | 1628.997 | 82.31 | 0.342 | 1640.4 | 641.1 | 52 | 0x4 | 0.0036 |
| base2-y3 | base2 | 12-17 1848 | S | D1 | 1635.415 | 82.64 | 0.000 | 1645.2 | 635.8 | 54 | 0x4 | 0.0054 |
| y4-fast | y4 | 12-17 1848 | S | F | 1081.814 | 54.66 | 0.000 | 1972.5 | 177.6 | 44 | 0x4 | 0.0000 |
| y4-sxm | y4 | 12-17 1848 | S | D2 | 1625.043 | 82.11 | 0.220 | 1631.9 | 641.8 | 54 | 0x4 | 0.0054 |
| base2-y4 | base2 | 12-17 1849 | S | D1 | 1633.581 | 82.55 | 0.000 | 1633.5 | 641.6 | 56 | 0x4 | 0.0054 |
| r2-fast | r2 | 12-17 1849 | S | F | 29.868 | 1.51 | 0.000 | 1980.0 | 402.7 | 40 | 0x0 | 0.0000 |
| x5-fast | x5 | 12-17 1851 | S | F | 1101.056 | 55.64 | 0.000 | 1947.9 | 190.1 | 42 | 0x4 | 0.0000 |
| x5-sxm | x5 | 12-17 1851 | S | D2 | 1644.574 | 83.10 | 0.356 | 1638.8 | 640.3 | 54 | 0x4 | 0.0073 |
| base2-x5 | base2 | 12-17 1851 | S | D1 | 1633.188 | 82.53 | 0.000 | 1638.9 | 642.0 | 55 | 0x4 | 0.0072 |
| v5-fast | v5 | 12-17 1852 | S | F | 1155.206 | 58.37 | 0.000 | 1967.1 | 177.6 | 38 | 0x4 | 0.0000 |
| v5-sxm | v5 | 12-17 1852 | S | D2 | 1628.395 | 82.28 | 0.102 | 1632.7 | 641.9 | 55 | 0x4 | 0.0054 |
| base2-v5 | base2 | 12-17 1852 | S | D1 | 1632.720 | 82.50 | 0.000 | 1647.8 | 634.8 | 56 | 0x4 | 0.0054 |
| base2-x5a | base2 | 12-17 1853 | S | D2 | 1633.054 | 82.52 | 0.195 | 1637.9 | 640.7 | 56 | 0x4 | 0.0054 |
| x5-bracket | x5 | 12-17 1853 | S | D3 | 1633.600 | 82.55 | 0.365 | 1629.7 | 642.1 | 60 | 0x4 | 0.0054 |
| base2-x5b | base2 | 12-17 1853 | S | D2 | 1625.106 | 82.12 | 0.057 | 1625.8 | 642.7 | 61 | 0x4 | 0.0072 |
| z1-fast | z1 | 12-17 1854 | S | F | 1139.488 | 57.58 | 0.000 | 1962.5 | 184.0 | 47 | 0x4 | 0.0000 |
| z1-sxm | z1 | 12-17 1854 | S | D2 | 1630.542 | 82.39 | 0.182 | 1633.2 | 641.4 | 58 | 0x4 | 0.0054 |
| base2-z1 | base2 | 12-17 1854 | S | D1 | 1628.896 | 82.31 | 0.000 | 1629.7 | 644.4 | 59 | 0x4 | 0.0054 |
| x6-fast | x6 | 12-17 1855 | S | F | 1163.285 | 58.78 | 0.000 | 1945.0 | 180.9 | 41 | 0x4 | 0.0000 |
| x6-sxm | x6 | 12-17 1855 | S | D2 | 1645.597 | 83.15 | 0.191 | 1634.9 | 643.2 | 54 | 0x4 | 0.0036 |
| base2-x6 | base2 | 12-17 1856 | S | D1 | 1635.232 | 82.63 | 0.000 | 1640.3 | 640.4 | 55 | 0x4 | 0.0054 |
| z3-fast | z3 | 12-17 1857 | S | F | 1090.871 | 55.12 | 0.000 | 1960.7 | 166.7 | 34 | 0x4 | 0.0000 |
| z3-sxm | z3 | 12-17 1857 | S | D2 | 1641.086 | 82.93 | 0.135 | 1644.9 | 639.0 | 52 | 0x4 | 0.0073 |
| base2-z3 | base2 | 12-17 1858 | S | D1 | 1636.656 | 82.70 | 0.000 | 1639.1 | 640.4 | 54 | 0x4 | 0.0072 |
| x7-fast | x7 | 12-17 1858 | S | F | 1163.861 | 58.81 | 0.000 | 1947.5 | 187.7 | 42 | 0x4 | 0.0000 |
| x7-sxm | x7 | 12-17 1858 | S | D2 | 1648.003 | 83.27 | 0.315 | 1639.5 | 640.7 | 54 | 0x4 | 0.0054 |
| base2-x7 | base2 | 12-17 1859 | S | D1 | 1634.196 | 82.58 | 0.000 | 1633.3 | 642.7 | 55 | 0x4 | 0.0054 |
| base2-x7a | base2 | 12-17 1900 | S | D1 | 1641.806 | 82.96 | 0.000 | 1643.4 | 641.4 | 51 | 0x4 | 0.0072 |
| x7-pair1 | x7 | 12-17 1900 | S | D2 | 1643.278 | 83.04 | 0.059 | 1631.4 | 646.3 | 55 | 0x4 | 0.0073 |
| x8-fast | x8 | 12-17 1900 | S | F | 1155.188 | 58.37 | 0.000 | 1945.7 | 168.5 | 39 | 0x4 | 0.0000 |
| x8-sxm | x8 | 12-17 1900 | S | D2 | 1621.760 | 81.95 | 0.215 | 1614.9 | 645.2 | 53 | 0x4 | 0.0054 |
| base2-x7b | base2 | 12-17 1900 | S | D2 | 1631.720 | 82.45 | 0.218 | 1628.5 | 652.8 | 58 | 0x4 | 0.0054 |
| base2-x8 | base2 | 12-17 1900 | S | D1 | 1610.706 | 81.39 | 0.000 | 1609.4 | 646.7 | 55 | 0x4 | 0.0036 |
| x7-pair2 | x7 | 12-17 1900 | S | D2 | 1636.984 | 82.72 | 0.240 | 1632.7 | 640.3 | 59 | 0x4 | 0.0072 |
| base2-x7c | base2 | 12-17 1901 | S | D1 | 1627.549 | 82.24 | 0.000 | 1633.3 | 644.6 | 59 | 0x4 | 0.0054 |
| x9-fast | x9 | 12-17 1901 | S | F | 1137.036 | 57.46 | 0.000 | 1941.4 | 170.5 | 45 | 0x4 | 0.0000 |
| x9-sxm | x9 | 12-17 1901 | S | D2 | 1634.110 | 82.57 | 0.280 | 1634.6 | 642.7 | 56 | 0x4 | 0.0054 |
| base2-x9 | base2 | 12-17 1902 | S | D1 | 1630.262 | 82.38 | 0.000 | 1635.5 | 644.9 | 57 | 0x4 | 0.0072 |
| y5-fast | y5 | 12-17 1902 | S | F | 1162.942 | 58.76 | 0.000 | 1954.3 | 186.2 | 40 | 0x4 | 0.0000 |
| y5-sxm | y5 | 12-17 1902 | S | D2 | 1634.784 | 82.61 | 0.349 | 1636.2 | 642.5 | 55 | 0x4 | 0.0072 |
| base2-y5 | base2 | 12-17 1903 | S | D1 | 1632.479 | 82.49 | 0.000 | 1634.5 | 641.7 | 56 | 0x4 | 0.0054 |
| g6-fast | g6 | 12-17 1904 | S | F | 1130.117 | 57.11 | 0.000 | 1952.1 | 166.7 | 40 | 0x4 | 0.6387 |
| g6-sxm | g6 | 12-17 1904 | S | D2 | 1620.847 | 81.90 | 0.300 | 1628.7 | 643.0 | 53 | 0x4 | 0.0072 |
| base2-g6 | base2 | 12-17 1904 | S | D1 | 1636.814 | 82.71 | 0.000 | 1640.1 | 640.2 | 55 | 0x4 | 0.0072 |
| z4-fast | z4 | 12-17 1904 | S | F | 1144.079 | 57.81 | 0.000 | 1962.5 | 157.8 | 38 | 0x4 | 0.0000 |
| z4-sxm | z4 | 12-17 1904 | S | D2 | 1610.198 | 81.36 | 0.122 | 1617.4 | 642.6 | 53 | 0x4 | 0.0071 |
| base2-z4 | base2 | 12-17 1905 | S | D1 | 1611.776 | 81.44 | 0.000 | 1606.2 | 646.0 | 54 | 0x4 | 0.0053 |
| g7-fast | g7 | 12-17 1906 | S | F | 30.535 | 1.54 | 0.000 | 1980.0 | 394.5 | 37 | 0x0 | 0.0000 |
| v6-fast | v6 | 12-17 1907 | S | F | 1162.724 | 58.75 | 0.000 | 1967.5 | 165.2 | 39 | 0x4 | 0.0000 |
| v6-sxm | v6 | 12-17 1907 | S | D2 | 1636.703 | 82.70 | 0.310 | 1648.8 | 637.3 | 52 | 0x4 | 0.0054 |
| base2-v6 | base2 | 12-17 1907 | S | D1 | 1638.440 | 82.79 | 0.000 | 1640.3 | 641.0 | 54 | 0x4 | 0.0054 |
| r3-fast | r3 | 12-17 1910 | S | F | 1140.837 | 57.65 | 0.000 | 1947.9 | 184.8 | 39 | 0x4 | 0.0000 |
| r3-sxm | r3 | 12-17 1910 | S | D2 | 1650.338 | 83.39 | 0.265 | 1644.2 | 639.3 | 52 | 0x4 | 0.0055 |
| base2-r3 | base2 | 12-17 1911 | S | D1 | 1637.166 | 82.73 | 0.000 | 1640.1 | 643.2 | 54 | 0x4 | 0.0054 |
| x10-fast | x10 | 12-17 1911 | S | F | 1123.143 | 56.75 | 0.000 | 1950.0 | 181.3 | 42 | 0x4 | 0.0000 |
| x10-sxm | x10 | 12-17 1911 | S | D2 | 1647.866 | 83.27 | 0.264 | 1639.2 | 637.4 | 53 | 0x4 | 0.0073 |
| base2-x10 | base2 | 12-17 1912 | S | D1 | 1636.676 | 82.70 | 0.000 | 1642.0 | 639.5 | 54 | 0x4 | 0.0054 |
| r4-fast | r4 | 12-17 1912 | S | F | 1162.000 | 58.72 | 0.000 | 1960.7 | 152.3 | 42 | 0x4 | 0.0000 |
| r4-sxm | r4 | 12-17 1912 | S | D2 | 1646.336 | 83.19 | 0.303 | 1640.3 | 637.8 | 54 | 0x4 | 0.0073 |
| base2-r4 | base2 | 12-17 1913 | S | D1 | 1634.939 | 82.61 | 0.000 | 1640.3 | 643.1 | 55 | 0x4 | 0.0054 |
| k3-fast | k3 | 12-17 1914 | S | F | 1092.184 | 55.19 | 0.000 | 1945.7 | 183.0 | 38 | 0x4 | 0.0000 |
| k3-sxm | k3 | 12-17 1914 | S | D2 | 1643.392 | 83.04 | 0.284 | 1643.3 | 642.3 | 52 | 0x4 | 0.0054 |
| base2-k3 | base2 | 12-17 1915 | S | D1 | 1637.107 | 82.72 | 0.000 | 1639.1 | 642.0 | 54 | 0x4 | 0.0054 |
| x11-fast | x11 | 12-17 1916 | S | F | 1166.263 | 58.93 | 0.000 | 1945.0 | 175.6 | 35 | 0x4 | 0.0000 |
| base2-x11a | base2 | 12-17 1916 | S | D1 | 1642.206 | 82.98 | 0.000 | 1645.3 | 645.0 | 51 | 0x4 | 0.0036 |
| x11-sxm | x11 | 12-17 1916 | S | D3 | 1645.056 | 83.13 | 0.344 | 1631.8 | 641.9 | 57 | 0x4 | 0.0054 |
| base2-x11b | base2 | 12-17 1916 | S | D2 | 1629.433 | 82.34 | 0.146 | 1630.9 | 642.0 | 59 | 0x4 | 0.0054 |
| y6-fast | y6 | 12-17 1917 | S | F | 1064.396 | 53.78 | 0.000 | 1937.5 | 163.1 | 39 | 0x4 | 0.0000 |
| y6-sxm | y6 | 12-17 1917 | S | D2 | 1601.750 | 80.94 | 0.255 | 1609.8 | 643.0 | 53 | 0x4 | 0.0035 |
| base2-y6 | base2 | 12-17 1917 | S | D1 | 1609.222 | 81.31 | 0.000 | 1613.6 | 643.6 | 55 | 0x4 | 0.0053 |
| z6-fast | z6 | 12-17 1918 | S | F | 1104.050 | 55.79 | 0.000 | 1962.9 | 162.6 | 42 | 0x4 | 0.6239 |
| z6-sxm | z6 | 12-17 1918 | S | D2 | 1579.220 | 79.80 | 0.440 | 1667.5 | 646.0 | 53 | 0x4 | 0.0052 |
| base2-z6 | base2 | 12-17 1918 | S | D1 | 1632.797 | 82.51 | 0.000 | 1631.1 | 644.2 | 55 | 0x4 | 0.0054 |
| p3-fast | p3 | 12-17 1919 | S | F | 1041.390 | 52.62 | 0.000 | 1954.3 | 188.0 | 41 | 0x4 | 0.0000 |
| p3-sxm | p3 | 12-17 1919 | S | D2 | 1501.047 | 75.85 | 0.215 | 1667.2 | 645.4 | 53 | 0x4 | 0.0066 |
| base2-p3 | base2 | 12-17 1920 | S | D1 | 1634.303 | 82.58 | 0.000 | 1636.0 | 643.3 | 55 | 0x4 | 0.0072 |
| a2-fast | a2 | 12-17 1920 | S | F | 1140.925 | 57.65 | 0.000 | 1942.5 | 166.3 | 44 | 0x4 | 0.0000 |
| a2-sxm | a2 | 12-17 1920 | S | D2 | 1633.715 | 82.55 | 0.408 | 1635.7 | 641.6 | 54 | 0x4 | 0.0054 |
| base2-a2 | base2 | 12-17 1921 | S | D1 | 1635.253 | 82.63 | 0.000 | 1635.2 | 642.7 | 56 | 0x4 | 0.0054 |
| q3-fast | q3 | 12-17 1921 | S | F | 1161.723 | 58.70 | 0.000 | 1937.5 | 191.1 | 42 | 0x4 | 0.0000 |
| q3-sxm | q3 | 12-17 1921 | S | D2 | 1644.871 | 83.12 | 0.234 | 1632.7 | 642.0 | 55 | 0x4 | 0.0055 |
| base2-q3 | base2 | 12-17 1922 | S | D1 | 1632.932 | 82.51 | 0.000 | 1633.3 | 641.0 | 56 | 0x4 | 0.0054 |
| i5-fast | i5 | 12-17 1922 | S | F | 1161.796 | 58.71 | 0.000 | 1965.0 | 146.8 | 38 | 0x4 | 0.0000 |
| i5-sxm | i5 | 12-17 1922 | S | D2 | 1644.272 | 83.09 | 0.320 | 1635.7 | 640.2 | 55 | 0x4 | 0.0072 |
| base2-i5 | base2 | 12-17 1923 | S | D1 | 1634.145 | 82.57 | 0.000 | 1634.8 | 638.6 | 57 | 0x4 | 0.0036 |
| q4-fast | q4 | 12-17 1923 | S | F | 1163.603 | 58.80 | 0.000 | 1940.0 | 173.6 | 43 | 0x4 | 0.0000 |
| q4-sxm | q4 | 12-17 1923 | S | D2 | 1645.182 | 83.13 | 0.110 | 1636.8 | 640.9 | 55 | 0x4 | 0.0055 |
| base2-q4 | base2 | 12-17 1924 | S | D1 | 1634.920 | 82.61 | 0.000 | 1641.3 | 638.8 | 56 | 0x4 | 0.0054 |
| w2-fast | w2 | 12-17 1924 | S | F | 1167.154 | 58.98 | 0.000 | 1940.0 | 191.6 | 35 | 0x4 | 0.0000 |
| w2-sxm | w2 | 12-17 1924 | S | D2 | 1613.730 | 81.54 | 0.297 | 1612.6 | 642.7 | 53 | 0x4 | 0.0036 |
| base2-w2 | base2 | 12-17 1924 | S | D1 | 1610.749 | 81.39 | 0.000 | 1607.4 | 643.6 | 55 | 0x4 | 0.0053 |
| w3-fast | w3 | 12-17 1925 | S | F | 1148.496 | 58.03 | 0.000 | 1973.6 | 183.8 | 41 | 0x4 | 0.6490 |
| w3-sxm | w3 | 12-17 1925 | S | D2 | 1644.004 | 83.07 | 0.228 | 1640.1 | 643.5 | 52 | 0x4 | 0.0073 |
| base2-w3 | base2 | 12-17 1926 | S | D1 | 1637.804 | 82.76 | 0.000 | 1648.5 | 634.1 | 54 | 0x4 | 0.0054 |
| x12-fast | x12 | 12-17 1927 | S | F | 1155.986 | 58.41 | 0.000 | 1942.5 | 184.0 | 40 | 0x4 | 0.0000 |
| x12-sxm | x12 | 12-17 1927 | S | D2 | 1650.849 | 83.42 | 0.321 | 1640.9 | 637.5 | 52 | 0x4 | 0.0055 |
| base2-x12 | base2 | 12-17 1927 | S | D1 | 1634.733 | 82.60 | 0.000 | 1640.6 | 639.1 | 54 | 0x4 | 0.0036 |
| base2-x12a | base2 | 12-17 1928 | S | D1 | 1609.581 | 81.33 | 0.000 | 1614.3 | 642.3 | 53 | 0x4 | 0.0053 |
| x12-pair1 | x12 | 12-17 1928 | S | D2 | 1616.219 | 81.67 | 0.216 | 1604.4 | 644.4 | 58 | 0x4 | 0.0071 |
| x13-fast | x13 | 12-17 1928 | S | F | 1159.566 | 58.59 | 0.000 | 1940.0 | 167.9 | 36 | 0x4 | 0.0000 |
| x13-sxm | x13 | 12-17 1928 | S | D2 | 1652.576 | 83.51 | 0.258 | 1641.8 | 636.7 | 53 | 0x4 | 0.0055 |
| base2-x12b | base2 | 12-17 1929 | S | D2 | 1600.911 | 80.89 | 0.164 | 1605.8 | 642.7 | 61 | 0x4 | 0.0053 |
| base2-x13 | base2 | 12-17 1929 | S | D1 | 1634.649 | 82.60 | 0.000 | 1644.2 | 635.7 | 55 | 0x4 | 0.0036 |
| x12-pair2 | x12 | 12-17 1929 | S | D2 | 1610.111 | 81.36 | 0.106 | 1597.7 | 643.1 | 62 | 0x4 | 0.0053 |
| base2-x12c | base2 | 12-17 1929 | S | D1 | 1605.109 | 81.11 | 0.000 | 1608.8 | 639.2 | 62 | 0x4 | 0.0035 |
| x13-local | x13 | 12-17 1930 | S | L | 1658.089 | 83.78 | 0.794 | 1857.0 | 329.4 | 56 | 0x4 | 0.0000 |
| m1-fast | m1 | 12-17 1930 | S | F | 1043.291 | 52.72 | 0.000 | 1965.0 | 171.8 | 40 | 0x4 | 0.0000 |
| base2-x13a | base2 | 12-17 1930 | S | D1 | 1604.849 | 81.09 | 0.000 | 1610.5 | 643.4 | 58 | 0x4 | 0.0053 |
| m1-sxm | m1 | 12-17 1930 | S | D2 | 1505.997 | 76.10 | 0.192 | 1643.2 | 643.4 | 52 | 0x4 | 0.0050 |
| x13-pair1 | x13 | 12-17 1930 | S | D2 | 1613.243 | 81.52 | 0.177 | 1599.0 | 644.6 | 61 | 0x4 | 0.0053 |
| base2-m1 | base2 | 12-17 1930 | S | D1 | 1635.644 | 82.65 | 0.000 | 1632.8 | 638.7 | 55 | 0x4 | 0.0054 |
| base2-x13b | base2 | 12-17 1930 | S | D2 | 1603.026 | 81.00 | 0.327 | 1606.2 | 642.0 | 62 | 0x4 | 0.0053 |
| x13-pair2 | x13 | 12-17 1931 | S | D2 | 1619.499 | 81.83 | 0.024 | 1603.2 | 643.2 | 63 | 0x4 | 0.0054 |
| base2-x13c | base2 | 12-17 1931 | S | D1 | 1602.381 | 80.97 | 0.000 | 1605.2 | 643.9 | 62 | 0x4 | 0.0035 |
| m2-fast | m2 | 12-17 1931 | S | F | 1125.876 | 56.89 | 0.000 | 1932.5 | 166.9 | 39 | 0x4 | 0.0000 |
| m2-sxm | m2 | 12-17 1931 | S | D2 | 1593.811 | 80.54 | 0.393 | 1627.3 | 642.2 | 52 | 0x4 | 0.0035 |
| base2-m2 | base2 | 12-17 1932 | S | D1 | 1636.646 | 82.70 | 0.000 | 1647.8 | 634.4 | 54 | 0x4 | 0.0036 |
| x14-fast | x14 | 12-17 1932 | S | F | 1121.251 | 56.66 | 0.000 | 1970.0 | 150.3 | 37 | 0x4 | 0.0000 |
| x14-sxm | x14 | 12-17 1932 | S | D2 | 1618.953 | 81.81 | 0.162 | 1605.0 | 642.7 | 57 | 0x4 | 0.0054 |
| base2-x14 | base2 | 12-17 1933 | S | D1 | 1602.549 | 80.98 | 0.000 | 1607.1 | 638.6 | 58 | 0x4 | 0.0053 |
| m3-fast | m3 | 12-17 1933 | S | F | 1097.961 | 55.48 | 0.000 | 1940.0 | 171.2 | 45 | 0x4 | 0.0000 |
| m3-sxm | m3 | 12-17 1933 | S | D2 | 1562.670 | 78.96 | 0.291 | 1585.8 | 646.9 | 58 | 0x4 | 0.0035 |
| base2-m3 | base2 | 12-17 1934 | S | D1 | 1602.248 | 80.96 | 0.000 | 1626.4 | 624.1 | 60 | 0x4 | 0.0053 |
| x15-fast | x15 | 12-17 1934 | S | F | 1153.954 | 58.31 | 0.000 | 1942.5 | 160.6 | 41 | 0x4 | 0.0000 |
| base2-x15a | base2 | 12-17 1934 | S | D1 | 1645.652 | 83.16 | 0.000 | 1647.8 | 639.4 | 49 | 0x4 | 0.0073 |
| x15-pair1 | x15 | 12-17 1934 | S | D2 | 1651.665 | 83.46 | 0.102 | 1638.6 | 640.6 | 54 | 0x4 | 0.0055 |
| base2-x15b | base2 | 12-17 1934 | S | D2 | 1632.915 | 82.51 | 0.102 | 1634.2 | 642.5 | 57 | 0x4 | 0.0072 |
| x15-pair2 | x15 | 12-17 1935 | S | D2 | 1644.212 | 83.08 | 0.187 | 1628.5 | 639.7 | 59 | 0x4 | 0.0054 |
| m4-fast | m4 | 12-17 1935 | S | F | 1107.795 | 55.98 | 0.000 | 1950.0 | 155.4 | 40 | 0x4 | 0.0000 |
| m4-sxm | m4 | 12-17 1935 | S | D2 | 1605.131 | 81.11 | 0.298 | 1604.8 | 641.3 | 54 | 0x4 | 0.0053 |
| base2-x15c | base2 | 12-17 1935 | S | D1 | 1627.066 | 82.22 | 0.000 | 1631.4 | 645.8 | 59 | 0x4 | 0.0072 |
| base2-m4 | base2 | 12-17 1935 | S | D1 | 1609.734 | 81.34 | 0.000 | 1608.6 | 640.3 | 56 | 0x4 | 0.0036 |
| x16-fast | x16 | 12-17 1935 | S | F | 1134.155 | 57.31 | 0.000 | 1957.5 | 165.0 | 40 | 0x4 | 0.0000 |
| x16-sxm | x16 | 12-17 1935 | S | D2 | 1659.125 | 83.84 | 0.329 | 1643.0 | 639.3 | 54 | 0x4 | 0.0037 |
| base2-x16 | base2 | 12-17 1936 | S | D1 | 1639.887 | 82.86 | 0.000 | 1640.4 | 643.2 | 55 | 0x4 | 0.0036 |
| x16-local | x16 | 12-17 1936 | S | L | 1689.895 | 85.39 | 1.461 | 1872.0 | 316.0 | 48 | 0x4 | 0.0301 |
| base2-x16a | base2 | 12-17 1936 | S | D1 | 1641.185 | 82.93 | 0.000 | 1639.7 | 645.4 | 52 | 0x4 | 0.0036 |
| x17-fast | x17 | 12-17 1936 | S | F | 1155.643 | 58.40 | 0.000 | 1962.5 | 160.3 | 43 | 0x4 | 0.0000 |
| x17-sxm | x17 | 12-17 1936 | S | D2 | 1620.903 | 81.91 | 0.353 | 1605.4 | 643.5 | 56 | 0x4 | 0.0054 |
| x16-pair1 | x16 | 12-17 1936 | S | D2 | 1649.525 | 83.35 | 0.189 | 1630.8 | 641.7 | 56 | 0x4 | 0.0055 |
| base2-x17 | base2 | 12-17 1937 | S | D1 | 1601.255 | 80.91 | 0.000 | 1605.7 | 640.0 | 58 | 0x4 | 0.0071 |
| base2-x16b | base2 | 12-17 1937 | S | D2 | 1629.880 | 82.36 | 0.215 | 1630.6 | 640.8 | 59 | 0x4 | 0.0036 |
| x16-pair2 | x16 | 12-17 1937 | S | D2 | 1641.601 | 82.95 | 0.044 | 1624.7 | 645.0 | 60 | 0x4 | 0.0054 |
| base2-x16c | base2 | 12-17 1937 | S | D1 | 1626.429 | 82.18 | 0.000 | 1633.3 | 644.9 | 60 | 0x4 | 0.0036 |
| x18-fast | x18 | 12-17 1938 | S | F | 1135.145 | 57.36 | 0.000 | 1965.0 | 164.2 | 40 | 0x4 | 0.0000 |
| x18-local | x18 | 12-17 1938 | S | L | 1666.186 | 84.19 | 1.342 | 1854.0 | 324.4 | 52 | 0x4 | 0.0292 |
| base2-x18a | base2 | 12-17 1938 | S | D1 | 1605.088 | 81.11 | 0.000 | 1608.6 | 643.0 | 56 | 0x4 | 0.0053 |
| x17-local | x17 | 12-17 1938 | S | L | 1695.596 | 85.68 | 0.603 | 1875.0 | 331.2 | 50 | 0x4 | 0.0000 |
| x18-pair1 | x18 | 12-17 1938 | S | D2 | 1618.081 | 81.76 | 0.055 | 1603.1 | 643.5 | 59 | 0x4 | 0.0036 |
| base2-x17a | base2 | 12-17 1938 | S | D1 | 1637.956 | 82.77 | 0.000 | 1639.2 | 641.0 | 54 | 0x4 | 0.0036 |
| x17-pair1 | x17 | 12-17 1938 | S | D2 | 1647.393 | 83.24 | 0.294 | 1627.2 | 646.7 | 57 | 0x4 | 0.0055 |
| base2-x18b | base2 | 12-17 1939 | S | D2 | 1603.960 | 81.05 | 0.393 | 1609.0 | 641.6 | 62 | 0x4 | 0.0071 |
| base2-x17b | base2 | 12-17 1939 | S | D2 | 1629.696 | 82.35 | 0.077 | 1629.0 | 642.9 | 58 | 0x4 | 0.0054 |
| x18-pair2 | x18 | 12-17 1939 | S | D2 | 1618.923 | 81.81 | 0.368 | 1602.7 | 644.8 | 63 | 0x4 | 0.0054 |
| x17-pair2 | x17 | 12-17 1939 | S | D2 | 1643.168 | 83.03 | 0.080 | 1627.2 | 642.8 | 59 | 0x4 | 0.0054 |
| base2-x18c | base2 | 12-17 1939 | S | D1 | 1605.531 | 81.13 | 0.000 | 1606.9 | 643.8 | 62 | 0x4 | 0.0053 |
| base2-x17c | base2 | 12-17 1939 | S | D1 | 1630.200 | 82.37 | 0.000 | 1636.5 | 644.4 | 58 | 0x4 | 0.0054 |
| s2-fast | s2 | 12-17 1940 | S | F | 1150.970 | 58.16 | 0.000 | 1939.3 | 154.4 | 42 | 0x4 | 0.0000 |
| s2-sxm | s2 | 12-17 1940 | S | D2 | 1622.262 | 81.97 | 0.026 | 1605.4 | 642.9 | 58 | 0x4 | 0.0054 |
| base2-s2 | base2 | 12-17 1941 | S | D1 | 1603.942 | 81.05 | 0.000 | 1613.8 | 637.0 | 59 | 0x4 | 0.0053 |
| s3-fast | s3 | 12-17 1943 | S | F | 1156.740 | 58.45 | 0.000 | 1967.5 | 167.5 | 38 | 0x4 | 0.0000 |
| s3-sxm | s3 | 12-17 1943 | S | D2 | 1623.308 | 82.03 | 0.185 | 1610.9 | 642.9 | 56 | 0x4 | 0.0054 |
| base2-s3 | base2 | 12-17 1944 | S | D1 | 1604.321 | 81.07 | 0.000 | 1611.9 | 642.2 | 58 | 0x4 | 0.0053 |
| s4-fast | s4 | 12-17 1944 | S | F | 1161.694 | 58.70 | 0.000 | 1960.0 | 173.3 | 45 | 0x4 | 0.0000 |
| s4-sxm | s4 | 12-17 1944 | S | D2 | 1620.445 | 81.88 | 0.276 | 1604.3 | 645.4 | 58 | 0x4 | 0.0054 |
| s3-local | s3 | 12-17 1945 | S | L | 1695.128 | 85.66 | 0.387 | 1873.3 | 329.4 | 45 | 0x4 | 0.0299 |
| base2-s4 | base2 | 12-17 1945 | S | D1 | 1601.591 | 80.93 | 0.000 | 1610.5 | 640.0 | 59 | 0x4 | 0.0035 |
| base2-s3a | base2 | 12-17 1945 | S | D1 | 1643.384 | 83.04 | 0.000 | 1641.9 | 641.3 | 50 | 0x4 | 0.0036 |
| s3-pair1 | s3 | 12-17 1945 | S | D2 | 1654.349 | 83.60 | 0.203 | 1635.4 | 642.7 | 55 | 0x4 | 0.0055 |
| base2-s3b | base2 | 12-17 1945 | S | D2 | 1631.524 | 82.44 | 0.058 | 1636.1 | 641.4 | 57 | 0x4 | 0.0072 |
| s5-fast | s5 | 12-17 1945 | S | F | 1093.906 | 55.28 | 0.000 | 1927.5 | 150.3 | 41 | 0x4 | 0.0000 |
| s5-sxm | s5 | 12-17 1945 | S | D2 | 1620.647 | 81.89 | 0.251 | 1604.4 | 640.8 | 58 | 0x4 | 0.0054 |
| s3-pair2 | s3 | 12-17 1946 | S | D2 | 1646.814 | 83.21 | 0.117 | 1626.4 | 644.1 | 59 | 0x4 | 0.0055 |
| base2-s5 | base2 | 12-17 1946 | S | D1 | 1602.555 | 80.98 | 0.000 | 1609.5 | 640.3 | 60 | 0x4 | 0.0053 |
| base2-s3c | base2 | 12-17 1946 | S | D1 | 1628.913 | 82.31 | 0.000 | 1631.4 | 638.5 | 59 | 0x4 | 0.0054 |
| r5-fast | r5 | 12-17 1947 | S | F | 1135.001 | 57.35 | 0.000 | 1970.0 | 172.4 | 45 | 0x4 | 0.0000 |
| r5-sxm | r5 | 12-17 1947 | S | D2 | 1621.430 | 81.93 | 0.208 | 1606.2 | 645.1 | 58 | 0x4 | 0.0054 |
| base2-r5 | base2 | 12-17 1947 | S | D1 | 1600.898 | 80.89 | 0.000 | 1609.5 | 640.8 | 59 | 0x4 | 0.0053 |
| prod1-fast | prod1 | 12-17 1948 | S | F | 1151.420 | 58.18 | 0.000 | 1955.0 | 155.7 | 47 | 0x4 | 0.0000 |
| prod1-local | prod1 | 12-17 1948 | S | L | 1664.548 | 84.11 | 0.672 | 1858.5 | 346.2 | 53 | 0x4 | 0.0296 |
| base2-prod1a | base2 | 12-17 1948 | S | D1 | 1606.362 | 81.17 | 0.000 | 1611.2 | 645.8 | 56 | 0x4 | 0.0053 |
| prod1-pair1 | prod1 | 12-17 1948 | S | D2 | 1618.156 | 81.77 | 0.176 | 1601.1 | 641.7 | 60 | 0x4 | 0.0054 |
| base2-prod1b | base2 | 12-17 1949 | S | D2 | 1603.251 | 81.01 | 0.335 | 1610.0 | 643.4 | 62 | 0x4 | 0.0053 |
| prod1-pair2 | prod1 | 12-17 1949 | S | D2 | 1620.322 | 81.88 | 0.141 | 1602.5 | 644.0 | 63 | 0x4 | 0.0054 |
| port1-fast | port1 | 12-17 1949 | S | F | 1143.643 | 57.79 | 0.000 | 1955.0 | 143.9 | 38 | 0x4 | 0.0000 |
| base2-prod1c | base2 | 12-17 1949 | S | D1 | 1605.590 | 81.13 | 0.000 | 1606.0 | 643.5 | 63 | 0x4 | 0.0053 |
| r6-fast | r6 | 12-17 1951 | S | F | 1142.863 | 57.75 | 0.000 | 1932.5 | 185.1 | 41 | 0x4 | 0.0000 |
| r6-sxm | r6 | 12-17 1951 | S | D2 | 1616.588 | 81.69 | 0.167 | 1606.7 | 640.9 | 56 | 0x4 | 0.0071 |
| base2-r6 | base2 | 12-17 1951 | S | D1 | 1604.496 | 81.08 | 0.000 | 1608.1 | 642.3 | 58 | 0x4 | 0.0053 |
| v9-fast | v9 | 12-17 1952 | S | F | 1155.627 | 58.39 | 0.000 | 1972.5 | 158.7 | 45 | 0x4 | 0.0000 |
| v9-sxm | v9 | 12-17 1952 | S | D2 | 1622.262 | 81.97 | 0.176 | 1607.8 | 643.0 | 57 | 0x4 | 0.0054 |
| base2-v9 | base2 | 12-17 1953 | S | D1 | 1604.187 | 81.06 | 0.000 | 1607.6 | 641.0 | 59 | 0x4 | 0.0035 |
| r7-fast | r7 | 12-17 1953 | S | F | 1110.645 | 56.12 | 0.000 | 1930.0 | 163.9 | 41 | 0x4 | 0.0000 |
| r7-sxm | r7 | 12-17 1953 | S | D2 | 1599.411 | 80.82 | 0.238 | 1611.0 | 642.3 | 59 | 0x4 | 0.0035 |
| base2-r7 | base2 | 12-17 1954 | S | D1 | 1601.027 | 80.90 | 0.000 | 1605.0 | 646.7 | 60 | 0x4 | 0.0053 |
| t5-fast | t5 | 12-17 1954 | S | F | 1144.775 | 57.85 | 0.000 | 1932.5 | 167.5 | 44 | 0x4 | 0.0000 |
| t5-sxm | t5 | 12-17 1954 | S | D2 | 1622.138 | 81.97 | 0.116 | 1600.8 | 642.3 | 59 | 0x4 | 0.0054 |
| base2-t5 | base2 | 12-17 1955 | S | D1 | 1602.449 | 80.97 | 0.000 | 1605.0 | 648.5 | 60 | 0x4 | 0.0035 |
| bl1-fast | bl1 | 12-17 1955 | S | F | 1125.771 | 56.89 | 0.000 | 1937.5 | 150.1 | 40 | 0x4 | 0.0000 |
| bl1-sxm | bl1 | 12-17 1955 | S | D2 | 1615.431 | 81.63 | 0.176 | 1607.1 | 641.2 | 58 | 0x4 | 0.0054 |
| base2-bl1 | base2 | 12-17 1956 | S | D1 | 1602.161 | 80.96 | 0.000 | 1601.0 | 640.8 | 59 | 0x4 | 0.0053 |
| t5-local | t5 | 12-17 1956 | S | L | 1699.370 | 85.87 | 0.718 | 1876.5 | 328.9 | 45 | 0x4 | 0.0302 |
| base2-t5a | base2 | 12-17 1956 | S | D1 | 1642.602 | 83.00 | 0.000 | 1645.2 | 639.2 | 50 | 0x4 | 0.0036 |
| bl2-fast | bl2 | 12-17 1956 | S | F | 1135.182 | 57.36 | 0.000 | 1950.0 | 182.8 | 42 | 0x4 | 0.0000 |
| bl2-sxm | bl2 | 12-17 1956 | S | D2 | 1610.021 | 81.36 | 0.170 | 1609.6 | 644.0 | 59 | 0x4 | 0.0053 |
| t5-pair1 | t5 | 12-17 1956 | S | D2 | 1656.171 | 83.69 | 0.298 | 1638.3 | 641.5 | 54 | 0x4 | 0.0055 |
| base2-bl2 | base2 | 12-17 1957 | S | D1 | 1601.407 | 80.92 | 0.000 | 1606.7 | 643.7 | 60 | 0x4 | 0.0035 |
| base2-t5b | base2 | 12-17 1957 | S | D2 | 1631.866 | 82.46 | 0.163 | 1634.5 | 640.3 | 57 | 0x4 | 0.0054 |
| t5-pair2 | t5 | 12-17 1957 | S | D2 | 1650.791 | 83.42 | 0.145 | 1637.5 | 635.4 | 58 | 0x4 | 0.0055 |
| j2-fast | j2 | 12-17 1957 | S | F | 1095.269 | 55.34 | 0.000 | 1925.0 | 158.0 | 41 | 0x4 | 0.0000 |
| base2-t5c | base2 | 12-17 1957 | S | D1 | 1628.418 | 82.28 | 0.000 | 1629.0 | 644.7 | 58 | 0x4 | 0.0036 |
| j2-sxm | j2 | 12-17 1957 | S | D2 | 1571.034 | 79.39 | 0.252 | 1570.9 | 643.9 | 58 | 0x4 | 0.0069 |
| base2-j2 | base2 | 12-17 1958 | S | D1 | 1601.442 | 80.92 | 0.000 | 1600.2 | 645.5 | 60 | 0x4 | 0.0053 |
| port5-fast | port5 | 12-17 1959 | S | F | 1086.470 | 54.90 | 0.000 | 1960.0 | 178.8 | 40 | 0x4 | 0.0000 |
