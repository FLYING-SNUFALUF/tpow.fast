#pragma once
#include "amx.h"

namespace amx::policy {
using Wide = unsigned __int128;
constexpr unsigned grain = drain;
constexpr uint64_t reserve = 2000000ull;
constexpr uint64_t maximum = uint64_t(1) << 62;
inline uint64_t clamp(Wide x) { return x > maximum ? maximum : uint64_t(x); }
inline unsigned capacity(uint64_t n) {
    return unsigned((n/16 > max_units ? max_units : n/16) / grain) * grain;
}

// CLOCK_PROCESS_CPUTIME_ID covers the caller, both AMX workers and
// any runtime threads in this process. Negative means relinquish the
// suffix, zero admits one bounded slice, positive is a wait in ns.
// No prediction about later GPU work enters this calculation.
inline int pause_ns(uint64_t w0, uint64_t p0, uint64_t w, uint64_t p) {
    if (!w0 || !p0 || w<w0 || p<p0) return -1;
    const Wide elapsed=w-w0, used=p-p0;
    if (elapsed>=50000000 && used*100>=elapsed*179) return -1;
    const Wide wake=((used+reserve)*100+target-1)/target;
    if (elapsed>=wake) return 0;
    const Wide dt=wake-elapsed;
    return dt>=800000 ? 800000 : int(dt);
}

struct Slots {
    unsigned live[8]{}, spare;
    explicit Slots(unsigned n):spare(n) {
        for (unsigned b=0;b<n;++b) live[b]=b;
    }
    void publish(unsigned b) {
        unsigned old=live[b];
        live[b]=spare;
        spare=old;
    }
};
struct Core { int cpu, package, id; };
inline bool same(Core a, Core b) {
    return a.cpu==b.cpu || (a.id>=0 && a.package>=0 && a.id==b.id && a.package==b.package);
}
// Prefer nonzero, even CPUs in the lower half if topology is masked.
// Workers additionally compare CPUID physical IDs after binding.
inline bool select(const Core* cpus, int count, int* ids,int wanted=threads) {
    Core selected[4];
    int n=0;
    for (int pass=0;pass<5;++pass) for (int i=0;i<count;++i) {
        Core a=cpus[i];
        if ((!a.cpu && pass<4) || ((a.cpu&1) && pass<2)) continue;
        if ((pass==0 || pass==2) && i>count/2) continue;
        bool distinct=true;
        for (int j=0;j<n;++j) {
            Core b=selected[j];
            if (same(a,b)) distinct=false;
            if ((a.id<0 || a.package<0 || b.id<0 || b.package<0) &&
                (a.cpu/2==b.cpu/2 || (count%2==0 &&
                 (a.cpu-b.cpu==count/2 || b.cpu-a.cpu==count/2)))) distinct=false;
        }
        if (!distinct) continue;
        ids[n]=a.cpu;
        selected[n++]=a;
        if (n==wanted) return true;
    }
    return false;
}
} // namespace amx::policy
