// FastHY4Flash CLI uses --cuda-profile to mark exactly one post-warmup request.
// Collect only successful graph launches. Keep callbacks allocation-free.
#include <cupti.h>
#include <cstdio>
#include <initializer_list>
#include <mutex>

namespace {
using Id = CUpti_CallbackId;
constexpr Id begin = CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000;
constexpr Id end = CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000;
constexpr Id create = CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000;
constexpr Id launch = CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000;
constexpr Id capture = CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000;
std::mutex guard;
cudaGraphExec_t graphs[32]{};
int count, errors, recaptures, calls[32];
bool measuring;
void CUPTIAPI report(void *, CUpti_CallbackDomain, Id id, const void *raw) {
    auto &cb = *static_cast<const CUpti_CallbackData *>(raw);
    if (cb.callbackSite != CUPTI_API_EXIT) return;
    std::lock_guard<std::mutex> lock(guard);
    if (!cb.functionReturnValue || *static_cast<const cudaError_t *>(cb.functionReturnValue) != cudaSuccess) {
        ++errors;
        return;
    }
    if (id == create) {
        if (measuring) ++recaptures;
        auto graph = static_cast<const cudaGraphInstantiate_v12000_params *>(cb.functionParams)->pGraphExec;
        if (count >= 32 || !graph || !*graph) ++errors;
        else graphs[count++] = *graph;
    } else if (id == begin) {
        if (measuring) ++errors;
        measuring = true;
    } else if (measuring && id == capture) ++recaptures;
    else if (measuring && id == launch) {
        auto graph = static_cast<const cudaGraphLaunch_v10000_params *>(cb.functionParams)->graphExec;
        for (int i = 0; i < count; ++i) {
            if (graph == graphs[i]) {
                ++calls[i];
                return;
            }
        }
        ++errors;
    } else if (measuring && id == end) {
        measuring = false;
        std::fprintf(stderr, "\nQA_HY_GRAPHS {\"errors\":%d,\"recapture\":%d,\"launches\":[", errors, recaptures);
        for (int i = 0; i < count; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", calls[i]);
        std::fputs("]}\n", stderr);
    }
}
} // namespace

extern "C" int InitializeInjection() {
    CUpti_SubscriberHandle subscriber{};
    if (cuptiSubscribe(&subscriber, report, nullptr) != CUPTI_SUCCESS) return 0;
    for (Id id : {begin, end, create, launch, capture})
        if (cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, id) != CUPTI_SUCCESS) return 0;
    return 1;
}
