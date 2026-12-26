#pragma once
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>

namespace qa {
inline void ok(cudaError_t result);
struct Kernel {
    const char *name;
    int ptx, binary;
};
inline Kernel identify(cudaGraphNode_t node) {
    cudaKernelNodeParams p{};
    const char *name = nullptr;
    cudaFuncAttributes attr{};
    if (cudaGraphKernelNodeGetParams(node, &p)==cudaSuccess &&
        cudaFuncGetName(&name,p.func)==cudaSuccess && name &&
        cudaFuncGetAttributes(&attr,p.func)==cudaSuccess)
        return {name,attr.ptxVersion,attr.binaryVersion};
#ifdef QA_PERF
    // Driver-registered cuBLAS functions are not always runtime stubs.
    (void)cudaGetLastError();
    CUDA_KERNEL_NODE_PARAMS params{};
    int ptx=0, binary=0;
    if (cuGraphKernelNodeGetParams(node,&params)==CUDA_SUCCESS &&
        cuFuncGetName(&name,params.func)==CUDA_SUCCESS && name &&
        cuFuncGetAttribute(&ptx,CU_FUNC_ATTRIBUTE_PTX_VERSION,params.func)==CUDA_SUCCESS &&
        cuFuncGetAttribute(&binary,CU_FUNC_ATTRIBUTE_BINARY_VERSION,params.func)==CUDA_SUCCESS)
        return {name,ptx,binary};
#endif
    throw std::runtime_error("missing kernel evidence");
}
inline void ok(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
inline int physical() {
    cudaDeviceProp props{};
#if defined(QA_PERF) && QA_TARGET_SM != QA_PHYSICAL_SM
    ok(actualProperties(&props, 0));
#else
    ok(cudaGetDeviceProperties(&props, 0));
#endif
    return props.major * 10 + props.minor;
}

// Timed batches contain only graph replays. Numerical checks are separate.
inline void measure(const char *id, cudaGraph_t graph, cudaGraphExec_t program,
                    cudaStream_t stream, int repeats = 1) {
    size_t count = 0;
    ok(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    ok(cudaGraphGetNodes(graph, nodes.data(), &count));
    std::string symbols;
    int copies = 0, clears = 0;
    for (auto node : nodes) {
        cudaGraphNodeType kind;
        ok(cudaGraphNodeGetType(node, &kind));
        if (kind == cudaGraphNodeTypeMemcpy) { ++copies; continue; }
        if (kind == cudaGraphNodeTypeMemset) { ++clears; continue; }
        if (kind == cudaGraphNodeTypeEmpty) continue;
        if (kind != cudaGraphNodeTypeKernel) throw std::runtime_error("unexpected CUDA graph node");
        auto info=identify(node);
        if (!symbols.empty()) symbols += ",";
        symbols += std::to_string(info.ptx) + "/" + std::to_string(info.binary) + "/" + info.name;
    }
    if (symbols.empty()) throw std::runtime_error("empty kernel evidence");
    cudaEvent_t begin, end;
    ok(cudaEventCreate(&begin));
    ok(cudaEventCreate(&end));
    auto batch = [&](int n) {
        ok(cudaEventRecord(begin, stream));
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < repeats; ++j) ok(cudaGraphLaunch(program, stream));
        ok(cudaEventRecord(end, stream));
        ok(cudaEventSynchronize(end));
        float ms = 0;
        ok(cudaEventElapsedTime(&ms, begin, end));
        if (!std::isfinite(ms) || ms <= 0) throw std::runtime_error("invalid event time");
        return ms * 1000.0f / n;
    };
    // Prime the graph before tuning the number of replays. Each sample
    // measures the complete workload, including any copies inside its graph.
    for (int i = 0; i < 6; ++i) ok(cudaGraphLaunch(program, stream));
    ok(cudaStreamSynchronize(stream));
    const float estimate = batch(8);
    const int n = std::clamp(int(std::ceil(1100.f / estimate)), 4, 512);
    float times[11];
    for (float &v : times) v = batch(n);
    ok(cudaEventDestroy(begin));
    ok(cudaEventDestroy(end));
    std::printf("\nQA_PERF %s %d %d %d %d %d %s", id, physical(), n, repeats, copies, clears, symbols.c_str());
    for (float v : times) std::printf(" %.6f", v);
    std::puts("");
}
template<class F>
inline void capture(const char *id, cudaStream_t stream, F run) {
    run();
    ok(cudaStreamSynchronize(stream));
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run();
    ok(cudaStreamEndCapture(stream, &graph));
    ok(cudaGraphInstantiate(&exec, graph, 0));
    measure(id, graph, exec, stream);
    ok(cudaGraphExecDestroy(exec));
    ok(cudaGraphDestroy(graph));
}
}
