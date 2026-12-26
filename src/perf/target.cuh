#pragma once
// A proxy must compile the target device branch, even on a newer GPU.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != QA_TARGET_SM * 10
#error Incorrect virtual SM
#endif
