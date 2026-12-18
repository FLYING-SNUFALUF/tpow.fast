// The AVX2 build omits AVX-512 entirely, including in the benchmark.
namespace T11_ENGINE {
#if T8_NATIVE
T11_ISA inline void row(const int32_t* src,const uint32_t* bias,int8_t* out) {
#if T11_AVX2
    __m256i v[4];
    #pragma GCC unroll 4
    for(int i=0;i<4;++i) {
        auto x=_mm256_load_si256(reinterpret_cast<const __m256i*>(src+8*i));
        auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias+8*i));
        auto m=_mm256_mullo_epi32(x,_mm256_set1_epi32(int(tpow::Q_MUL)));
        v[i]=_mm256_srli_epi32(_mm256_add_epi32(m,b),24);
    }
    auto lo=_mm256_packus_epi32(v[0],v[1]),hi=_mm256_packus_epi32(v[2],v[3]);
    // VPACKUS is lane local. Interleave low and high 128-bit halves.
    auto z=_mm256_permutevar8x32_epi32(_mm256_packus_epi16(lo,hi),
                                         _mm256_setr_epi32(0,4,1,5,2,6,3,7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),z);
#else
    __m128i v[2];
    #pragma GCC unroll 2
    for(int i=0;i<2;++i) {
        auto x=_mm512_load_si512(src+16*i),b=_mm512_loadu_si512(bias+16*i);
        auto m=_mm512_mullo_epi32(x,_mm512_set1_epi32(int(tpow::Q_MUL)));
        v[i]=_mm512_maskz_cvtepi32_epi8(0xffff,_mm512_maskz_srli_epi32(0xffff,_mm512_add_epi32(m,b),24));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),_mm256_set_m128i(v[1],v[0]));
#endif
}
#else
inline void row(const int32_t* src,const uint32_t* bias,int8_t* out) {
    uint8_t b[32];
    for(int j=0;j<32;++j) b[j]=uint8_t((uint32_t(src[j])*tpow::Q_MUL+bias[j])>>24);
#if T11_AVX2
    uint8_t lanes[32];
    for(int w=0;w<8;++w)
        __builtin_memcpy(lanes+w*4,b+(w%4)*8+(w/4)*4,4);
    for(int w=0;w<8;++w)
        __builtin_memcpy(out+w*4,lanes+(w%2)*16+(w/2)*4,4);
#else
    __builtin_memcpy(out,b,32);
#endif
}
#endif

template<int depth,int cols,bool pipe,bool streamA,bool streamB,bool profile>
T11_ISA inline void tile(Args& arg,const int8_t* a,const int8_t* w,
                          const uint32_t* bias,int8_t* y,int i,int j,
                          int strip,int count,int slot,Pending& prev) {
    constexpr int stride=cols==32?32:64;
    int32_t* sums=arg.batch.sums[pipe ? slot : 0];
    const int8_t* left=a+i*depth;
    const int8_t* right=w+j*depth;
    int8_t* dst=y+i*cols+(j/64)*2048+j%64;
    uint64_t begin=tick<profile>(),inside=0;
#if T8_NATIVE
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    // Split one next-panel prefetch over up to eight row tiles.
    int taps=count>=256?8:4;
    int step=2048/taps;
    const int8_t* future=nullptr;
    const int next=j+(arg.reverse?-32:32);
    if (depth==4096 && cols==4096 && plan.prefetch && unsigned(next)<unsigned(cols) && i<taps*32)
        future=w+next*depth+(i/32)*(32*depth/taps);
    #pragma GCC unroll 2
    for (int k=0;k<depth/64;++k,left+=2048,right+=2048) {
        if constexpr(streamA) { _tile_stream_loadd(4,left,64); _tile_stream_loadd(5,left+1024,64); }
        else { _tile_loadd(4,left,64); _tile_loadd(5,left+1024,64); }
        if constexpr(streamB) { _tile_stream_loadd(6,right,64); }
        else { _tile_loadd(6,right,64); }
        _tile_dpbssd(0,4,6);
        if constexpr(streamB) { _tile_stream_loadd(7,right+1024,64); }
        else { _tile_loadd(7,right+1024,64); }
        _tile_dpbssd(2,5,6); _tile_dpbssd(1,4,7);
        if (future) for(int off=0;off<step;off+=64)
            _mm_prefetch(reinterpret_cast<const char*>(future+k*step+off),_MM_HINT_T1);
        if constexpr(pipe) if(prev.dst && !(k&1)) {
            auto r=tick<profile>();
            row(prev.sums+(k/2)*32,prev.bias,prev.dst+(k/2)*64);
            if constexpr(profile) inside+=tick<true>()-r;
        }
        _tile_dpbssd(3,5,7);
    }
    auto split=tick<profile>();
    _tile_stored(0,sums,128); _tile_stored(1,sums+16,128);
    _tile_stored(2,sums+512,128); _tile_stored(3,sums+528,128);
#else
    (void)count;
    emulated_dot(left,right,depth/64,sums);
    if constexpr(pipe) if(prev.dst) for(int k=0;k<64;k+=2) {
        auto r=tick<profile>();
        row(prev.sums+k/2*32,prev.bias,prev.dst+k/2*64);
        if constexpr(profile) inside+=tick<true>()-r;
    }
    auto split=tick<profile>();
#endif
    if constexpr(pipe) prev={sums,bias+j,dst};
    else {
        #pragma GCC unroll 4
        for(int r=0;r<32;++r) row(sums+r*32,bias+j,dst+r*stride);
    }
    if constexpr(profile) {
        auto end=tick<true>();
        arg.stats.part[strip]+=split-begin-inside;
        arg.stats.part[strip==2?3:strip]+=inside+end-split;
    }
}

template<int depth,int cols,bool pipe,bool sa,bool sb,bool profile>
T11_ISA bool layer(Args& arg,int count,const int8_t* a,const int8_t* w,
                   const uint32_t* bias,int8_t* y) {
    constexpr int stage=depth==64?1:cols==32?4:2;
    static_assert(!pipe || (depth==4096 && cols==4096));
    for(int j0=0;j0<cols;j0+=256) {
        if(!budget()) return false;
#if T8_NATIVE
        _tile_loadconfig(&config);
#endif
        Pending prev{};
        int slot=0;
        const int end=j0+256<cols?j0+256:cols;
        for(int i0=0;i0<count;i0+=256) {
            int last=i0+256<count?i0+256:count;
            for(int u=plan.inner_j?i0:j0;u<(plan.inner_j?last:end);u+=32)
                for(int v=plan.inner_j?j0:i0;v<(plan.inner_j?end:last);v+=32) {
                    int i=plan.inner_j?u:v, j=plan.inner_j?v:u;
                    if constexpr(depth==4096 && cols==4096)
                        if (arg.reverse) j=cols-32-j;
                    tile<depth,cols,pipe,sa,sb,profile>(arg,a,w,bias,y,i,j,stage,count,slot,prev);
                    slot^=1;
                }
        }
        if constexpr(pipe) {
            auto t=tick<profile>();
            for(int r=0;r<32;++r) row(prev.sums+r*32,prev.bias,prev.dst+r*64);
            if constexpr(profile) arg.stats.part[3]+=tick<true>()-t;
        }
#if T8_NATIVE
        _tile_release();
#endif
    }
    return true;
}

template<int depth,int cols,bool profile,bool sa,bool sb>
inline bool invoke(Args& arg,int n,const int8_t* a,const int8_t* w,const uint32_t* b,int8_t* y) {
    if constexpr(depth==4096 && cols==4096)
        if (plan.overlap) return layer<depth,cols,true,sa,sb,profile>(arg,n,a,w,b,y);
    return layer<depth,cols,false,sa,sb,profile>(arg,n,a,w,b,y);
}
template<int depth,int cols,bool profile>
inline bool dispatch(Args& arg,int n,const int8_t* a,const int8_t* w,const uint32_t* b,int8_t* y) {
    if(plan.stream_a) {
        if(plan.stream_b) return invoke<depth,cols,profile,true,true>(arg,n,a,w,b,y);
        return invoke<depth,cols,profile,true,false>(arg,n,a,w,b,y);
    }
    if(plan.stream_b) return invoke<depth,cols,profile,false,true>(arg,n,a,w,b,y);
    return invoke<depth,cols,profile,false,false>(arg,n,a,w,b,y);
}
}
#undef T11_ENGINE
#undef T11_ISA
#undef T11_AVX2
