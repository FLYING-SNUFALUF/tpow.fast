#define TPOW_AMX_BATCH 2
#define TPOW_AMX_CHUNK 16
#define TPOW_AMX_STREAM_A 1
#define TPOW_AMX_STREAM_B 1
#define TPOW_AMX_SERP_J 1
#pragma once

#include <stdint.h>

// The optional wirepair adapter uses pre-scaled canonical biases.
#define TPOW_AMX11 1
#ifndef TPOW_AMX_OVERLAP_REQ
#define TPOW_AMX_OVERLAP_REQ 1
#endif
#ifndef TPOW_AMX_REQ_AVX2
#define TPOW_AMX_REQ_AVX2 1
#endif
#ifndef TPOW_AMX_STREAM_A
#define TPOW_AMX_STREAM_A 1
#endif
#ifndef TPOW_AMX_STREAM_B
#define TPOW_AMX_STREAM_B 1
#endif
#ifndef TPOW_AMX_CHUNK
#define TPOW_AMX_CHUNK 16
#endif
#ifndef TPOW_AMX_THREADS
#define TPOW_AMX_THREADS 2
#endif
#ifndef TPOW_AMX_W_PREFETCH
#define TPOW_AMX_W_PREFETCH 1
#endif
#ifndef TPOW_AMX_INNER
#define TPOW_AMX_INNER 0
#endif
#ifndef TPOW_AMX_BATCH
#define TPOW_AMX_BATCH 4
#endif
#ifndef TPOW_AMX_SERP_J
#define TPOW_AMX_SERP_J 0
#endif
namespace amx {
constexpr unsigned drain=1;
constexpr int threads=TPOW_AMX_THREADS, target=177;
struct Plan {
    unsigned big=TPOW_AMX_CHUNK;
    int workers=threads;
    bool overlap=TPOW_AMX_OVERLAP_REQ, avx2=TPOW_AMX_REQ_AVX2;
    bool stream_a=TPOW_AMX_STREAM_A,stream_b=TPOW_AMX_STREAM_B;
    bool prefetch=TPOW_AMX_W_PREFETCH,inner_j=TPOW_AMX_INNER;
    unsigned batch=TPOW_AMX_BATCH;
    bool serp=TPOW_AMX_SERP_J;
    constexpr bool valid() const {
        return big>=12 && big<=24 && batch>=1 && batch<=8 && avx2==bool(TPOW_AMX_REQ_AVX2) && workers==2;
    }
};
constexpr Plan defaults{};
static_assert(defaults.valid());
constexpr int width = 4096;
constexpr int max_units = 65536;
constexpr int weights = width * (64 + 4 * width + 32);
constexpr int biases = 5 * width + 32;

// TDPBSSD needs four consecutive K bytes per output channel. Each
// 32x64 panel contains two 16x16 tiles of 32-bit words.
struct alignas(64) Model {
    int8_t w[weights];
    uint32_t b[biases]; // natural b * Q_MUL modulo 2^32
};

constexpr int in_width(int l) { return l == 0 ? 64 : width; }
constexpr int out_width(int l) { return l == 5 ? 32 : width; }
constexpr int start(int l) { return l == 0 ? 0 : 64 * width + (l - 1) * width * width; }

bool supported();
bool check(const Model* model, const uint8_t* seed, const uint8_t* reference);
void begin(const uint8_t* seed, uint64_t end, uint64_t units);
void launch(const Model* model);
unsigned completed();
void observe(uint64_t n, uint64_t gpu_progress, unsigned batch, unsigned grid);
unsigned join();
const uint8_t* suffix(unsigned count);

#ifdef TPOW_AMX_BENCH
enum class Mode { exact, panel, profile, counters, timed };
struct Profile {
    uint64_t part[5]{}, total=0, cycles=0, thread_ns=0;
};
bool configure(Plan);
unsigned run(const Model*,const uint8_t*,uint64_t end,unsigned n,Mode,uint64_t ns=0);
Profile profile();
int available();
void prepare_panel(const Model*);
const int8_t* panel_output(int,unsigned);
#endif
} // namespace amx
