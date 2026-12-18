#pragma once
#include <stdint.h>
#ifndef TPOW_X_SWIZZLE
#define TPOW_X_SWIZZLE 64
#endif
#ifndef TPOW_W_SWIZZLE
#define TPOW_W_SWIZZLE 32
#endif
#ifdef __CUDACC__
#define WIRE_HD __host__ __device__
#else
#define WIRE_HD
#endif
namespace wire {
static_assert(TPOW_X_SWIZZLE==128 || TPOW_X_SWIZZLE==64 || TPOW_X_SWIZZLE==32);
static_assert(TPOW_W_SWIZZLE==128 || TPOW_W_SWIZZLE==64 || TPOW_W_SWIZZLE==32);
// One 32 KiB tile remains a single linear multicast. Planes start on
// 8 KiB boundaries. The K-major swizzle XORs byte bits starting at 4
// with the corresponding bits starting at 7 (PTX Swizzle<B,4,3>).
template<unsigned W>
WIRE_HD constexpr unsigned panel_byte(unsigned r,unsigned k) {
    const unsigned x=(k/W)*256*W + r*W + k%W;
    return x ^ ((x>>3)&(W-16));
}
template<unsigned W>
WIRE_HD constexpr unsigned address(unsigned row,unsigned packed_k) {
    return (packed_k/128*4096+row/256*256)*128 + panel_byte<W>(row%256,packed_k%128);
}
template<unsigned W>
WIRE_HD constexpr unsigned prg_vector(unsigned off,unsigned i) {
    if constexpr(W==128) return ((off&~63u)+16*i)^((off>>3)&112);
    return (off&~32767u)+panel_byte<W>((off>>7)&255,(off&64)+16*i);
}
template<unsigned W>
WIRE_HD constexpr uint64_t descriptor_high() {
    return ((W==128?1ull:W==64?2ull:3ull)<<62)|(uint64_t(W/2)<<32);
}
// W planes span a CTA, X planes span one warpgroup. Both descriptors
// encode the starting address in units of 16 bytes.
template<unsigned W,unsigned Rows=256>
WIRE_HD constexpr unsigned mma_step(unsigned j) {
    return (j*32/W)*Rows*(W/16)+(j*32%W)/16;
}
// Each 64x128 group occupies 8192 bytes. The store at row + 8
// uses the same XOR and advances exactly 8*X bytes within its plane.
template<unsigned X>
WIRE_HD constexpr unsigned xvec(unsigned r,unsigned v) {
    const unsigned x=r/64*8192+(v*16/X)*64*X+(r%64)*X+(v*16%X);
    return x ^ ((x>>3)&(X-16));
}
WIRE_HD constexpr unsigned packed(unsigned k) {
    return (k&~63u)+(k&6)*8+((k>>2)&14)+(k&1);
}
WIRE_HD constexpr unsigned logical(unsigned k) {
    return (k&~63u)+(k&14)*4+((k>>3)&6)+(k&1);
}
}
#undef WIRE_HD
