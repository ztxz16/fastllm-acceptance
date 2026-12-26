#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "devices/cuda/gdn_api.cuh"
#include "devices/cuda/tensor_ops.cuh"
#include "devices/cuda/qwen4_ops.cuh"
#include "devices/cuda/moe_api.cuh"
#include "devices/cuda/linear_api.cuh"
#include "app/memory.h"
#include <fastllm_runtime/paths.h>
#include <fastllm_runtime/kv/sparse.cuh>
#include "gguf.h"
#include <memory>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>
#include <string>
#include <stdexcept>
#ifdef QA_PERF
#include "core/runtime.h"
#include "../perf/dispatch.h"
#include "../perf/measure.h"
#endif

namespace {
using namespace q4core;
using Vec = std::vector<float>;
void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
void gpu(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
float fp16(float x) { return __half2float(__float2half_rn(x)); }
float silu(float x) { return x / (1.f + std::exp(-x)); }
Vec pattern(int n, int seed, float scale = 0.015625f) {
    Vec x(n);
    unsigned r = seed;
    for (float &v : x) {
        r = r * 1664525u + 1013904223u;
        v = (int(r >> 26) - 31) * scale;
    }
    return x;
}
struct Tensor : Data {
    Tensor(DataType type, const std::vector<int> &shape, const Vec &src = {}) : Data(type, shape) {
        dataDevice = CUDA;
        dataDeviceIds = {0};
        Allocate(false);
        require(cudaData != nullptr, "tensor allocation");
        if (src.empty()) gpu(cudaMemset(cudaData, 0, GetBytes()));
        else write(src);
    }
    void write(const Vec &src) {
        require(src.size() == Count(0), "tensor size");
        if (dataType == FLOAT32) gpu(cudaMemcpy(cudaData,src.data(),src.size()*4,cudaMemcpyHostToDevice));
        else {
            require(dataType==FLOAT16, "expected half");
            std::vector<half> h(src.begin(),src.end());
            gpu(cudaMemcpy(cudaData,h.data(),h.size()*2,cudaMemcpyHostToDevice));
        }
    }
};
template<class T> std::vector<T> download(const Data &x) {
    gpu(cudaDeviceSynchronize());
    std::vector<T> v(x.Count(0));
    gpu(cudaMemcpy(v.data(),x.cudaData,v.size()*sizeof(T),cudaMemcpyDeviceToHost));
    return v;
}
Vec values(const Data &x) {
    if (x.dataType==FLOAT32) return download<float>(x);
    require(x.dataType==FLOAT16, "unexpected output dtype");
    auto h=download<half>(x);
    return Vec(h.begin(), h.end());
}
void same(const std::string &tag, const Vec &actual, const Vec &expected, float tol = .001f) {
    require(actual.size()==expected.size() && !expected.empty(), tag+" shape");
    float peak=0;
    for (size_t i=0;i<expected.size();++i) {
        const float err = std::abs(actual[i]-expected[i]);
        peak = std::max(peak,err);
        if (!std::isfinite(err) || !(err <= tol*(1.f+std::abs(expected[i]))))
            throw std::runtime_error(tag+" ["+std::to_string(i)+"] "+std::to_string(actual[i])+" != "+std::to_string(expected[i]));
    }
    std::printf(" %s=%g",tag.c_str(),peak);
}
struct Graph {
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t exec=nullptr;
    template<typename F> void capture(F f, const char *kernel) {
        gpu(cudaDeviceSynchronize());
        gpu(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
        const bool ok=f();
        gpu(cudaStreamEndCapture(cudaStreamPerThread,&graph));
        require(ok && graph,"capture failed");
        size_t n=0;
        gpu(cudaGraphGetNodes(graph,nullptr,&n));
        std::vector<cudaGraphNode_t> nodes(n);
        gpu(cudaGraphGetNodes(graph,nodes.data(),&n));
        std::string kernels;
        int count=0;
        for (auto node : nodes) {
            cudaGraphNodeType kind;
            gpu(cudaGraphNodeGetType(node,&kind));
            require(kind!=cudaGraphNodeTypeMemAlloc && kind!=cudaGraphNodeTypeMemFree,"allocation in graph");
            if (kind!=cudaGraphNodeTypeKernel) continue;
            ++count;
#ifdef QA_PERF
            kernels+=std::string(qa::identify(node).name)+" ";
#elif CUDART_VERSION >= 12030
            cudaKernelNodeParams p{};
            gpu(cudaGraphKernelNodeGetParams(node,&p));
            const char *name=nullptr;
            gpu(cudaFuncGetName(&name,p.func));
            if (name) kernels+=std::string(name)+" ";
#endif
        }
        require(count>0,"empty graph");
#if CUDART_VERSION >= 12030
        require(kernels.find(kernel)!=std::string::npos, std::string("expected ")+kernel+" in "+kernels);
#else
#error CUDA 12.3 or newer required for kernel evidence
#endif
        gpu(cudaGraphInstantiate(&exec,graph,0));
        std::printf(" graph=%s nodes=%d", kernel,count);
    }
    void launch() {
        gpu(cudaGraphLaunch(exec,cudaStreamPerThread));
        gpu(cudaStreamSynchronize(cudaStreamPerThread));
    }
#ifdef QA_PERF
    void measure(const std::string &id, int repeats=1) {
        qa::measure(id.c_str(),graph,exec,cudaStreamPerThread,repeats);
    }
#endif
    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};

#include "gdn.inc"
#include "moe.inc"
#include "attention.inc"
#include "replay.inc"

} // namespace
int main(int argc,char **argv) {
    try {
        cudaDeviceProp prop{};
        gpu(cudaGetDeviceProperties(&prop,0));
        require(argc==2 && std::atoi(argv[1])==prop.major*10+prop.minor,"SM mismatch");
#ifdef QA_PERF
        require(qa::physical()==QA_PHYSICAL_SM && std::atoi(argv[1])==QA_TARGET_SM,"invalid proxy device");
        q4core::SetCudaGraph(true);
#endif
        Q4CudaSetDevice(0);
        std::setvbuf(stdout,nullptr,_IONBF,0);
        prefill();
#ifdef QA_PERF
        for (int rows:{1,2,4,8}) recurrence(rows);
#else
        for (int rows=1;rows<=8;rows++) recurrence(rows);
#endif
        flrt_paths_configure(flrt::paths::Experts);
        moe(DATA_GGUF_FORMAT,"iq3");
        moe(FP8_E4M3,"fp8");
        moe(NVFP4_BLOCK_16,"nvfp4");
        for(int length:{8195,65539}) qsa(length);
        for(int r:{4,8,16}) attention(r);
#ifndef QA_PERF
        sparse();
        gpu(cudaDeviceSynchronize());
#endif
        strictReplay();
        return 2;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"L1 failed: %s\n",e.what());
        return 1;
    }
}
