// Compile the actual portable CUDA arithmetic at each requested virtual SM.
// FastQ4's own split fixture exercises the cache and CPU/GPU routing graph.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>
#include "devices/cuda/cuda-gdn-step.cuh"
#include <fastllm_runtime/moe/fp4.cuh>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != FLRT_TEST_SM * 10
#error wrong virtual architecture
#endif
#define main split_fixture
#include "nvfp4-split.cu"
#undef main

namespace {
__global__ void step(half *out) {
    int lane=threadIdx.x;
    half state[4];
    float q[4], k[4];
    for(int j=0;j<4;j++) {
        int i=j*32+lane;
        state[j]=float(i%7-3)/64.f;
        q[j]=float(i%11-5)/32.f;
        k[j]=float(i%5-2)/16.f;
    }
    float dot=q4core::cuda_gdn::Step128<half,true>(state,q,k,.75f,.625f,.5f,.125f);
    for(int j=0;j<4;j++) out[j*32+lane]=state[j];
    if(!lane) out[128]=dot;
}
__global__ void expand(uint4 *out) {
    unsigned i=threadIdx.x;
    out[i]=flrt::moe::fp4::ExpandWord(i*0x01010101u,__floats2half2_rn(.5f,2.f));
}
}
int main() {
    cudaDeviceProp p{};
    if(cudaGetDeviceProperties(&p,0)!=cudaSuccess || p.major*10+p.minor!=FLRT_PHYSICAL_SM) return 77;
    if(split_fixture()!=0) return 1;
    half *d;
    check(cudaMalloc(&d,2048*sizeof(half)));
    step<<<1,32>>>(d);
    half output[2048];
    check(cudaMemcpy(output,d,129*sizeof(half),cudaMemcpyDeviceToHost));
    float projection=0, dot=0;
    for(int i=0;i<128;i++) projection+=float(i%7-3)/128.f*float(i%5-2)/16.f;
    for(int i=0;i<128;i++) {
        float s=float(i%7-3)/128.f+(.75f-projection)*.625f*float(i%5-2)/16.f;
        dot+=s*float(i%11-5)/32.f*.125f;
        if(float(output[i])!=float(half(s))) return 2;
    }
    if(float(output[128])!=float(half(dot))) return 3;
    expand<<<1,256>>>(reinterpret_cast<uint4*>(d));
    check(cudaMemcpy(output,d,sizeof(output),cudaMemcpyDeviceToHost));
    check(cudaFree(d));
    constexpr float levels[]={0,.5f,1,1.5f,2,3,4,6};
    for(int i=0;i<2048;i++) {
        int code=((i/8) >> ((i&1)*4)) & 15;
        float v=levels[code&7]*(code&8?-1:1)*(i&1?2.f:.5f);
        if(float(output[i])!=v) return 4;
    }
    std::printf("sm=%d GDN Step128, E2M1 and split graph PASS\n",FLRT_TEST_SM);
    return 0;
}
