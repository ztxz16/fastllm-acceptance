#pragma once
// Only the host dispatcher inside the isolated benchmark sees a virtual
// capability. The driver, allocation limits and GPU identity remain real.
#if QA_TARGET_SM != QA_PHYSICAL_SM
#if CUDART_VERSION < 13000
#define REAL_PROPS __real_cudaGetDeviceProperties_v2
#define WRAP_PROPS __wrap_cudaGetDeviceProperties_v2
#else
#define REAL_PROPS __real_cudaGetDeviceProperties
#define WRAP_PROPS __wrap_cudaGetDeviceProperties
#endif
extern "C" cudaError_t REAL_PROPS(cudaDeviceProp *, int);
inline cudaError_t actualProperties(cudaDeviceProp *p,int d) {return REAL_PROPS(p,d);}
extern "C" cudaError_t WRAP_PROPS(cudaDeviceProp *p, int d) {
    auto rc = actualProperties(p,d);
    if (rc == cudaSuccess) {
        p->major = QA_TARGET_SM / 10;
        p->minor = QA_TARGET_SM % 10;
    }
    return rc;
}
extern "C" cudaError_t __real_cudaDeviceGetAttribute(int *,cudaDeviceAttr,int);
extern "C" cudaError_t __wrap_cudaDeviceGetAttribute(int *v,cudaDeviceAttr attr,int dev) {
    auto rc = __real_cudaDeviceGetAttribute(v,attr,dev);
    if (rc == cudaSuccess && attr == cudaDevAttrComputeCapabilityMajor) *v = QA_TARGET_SM / 10;
    if (rc == cudaSuccess && attr == cudaDevAttrComputeCapabilityMinor) *v = QA_TARGET_SM % 10;
    return rc;
}
#endif
