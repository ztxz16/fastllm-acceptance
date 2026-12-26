// Single visible GPU only. The parent holds the admission lock and owns stdin.
#include <cuda_runtime.h>
#include <poll.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDA_CHECK(call) do { const auto rc = (call); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); return 1; } } while (0)

int main(int argc, char **argv) {
    const char *mask = std::getenv("CUDA_VISIBLE_DEVICES");
    if (argc != 2 || !mask || std::strncmp(mask, "GPU-", 4)) return 2;
    char *end = nullptr;
    const long mib = std::strtol(argv[1], &end, 10);
    if (*end || mib < 2048 || mib > 1048576) return 2;
    int count;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count != 1) return 2;

    constexpr size_t MiB = 1024 * 1024;
    const size_t requested = size_t(mib) * MiB;
    size_t before, total, after;
    CUDA_CHECK(cudaMemGetInfo(&before, &total));
    if (before <= requested + 64 * MiB || total - before > 1024 * MiB) {
        std::fprintf(stderr, "Device occupied or requested free budget too high\n");
        return 3;
    }
    void *ptr = nullptr;
    const size_t bytes = (before - requested) / MiB * MiB;
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
    CUDA_CHECK(cudaMemset(ptr, 0, bytes));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemGetInfo(&after, &total));
    std::printf("{\"freeMiB\":%zu,\"reservedMiB\":%zu}\n", after / MiB, bytes / MiB);
    std::fflush(stdout);
    // EOF/HUP on parent exit, with a hard upper bound even for a wedged client.
    pollfd pipe{0, POLLIN, 0};
    const int result = poll(&pipe, 1, 600000);
    CUDA_CHECK(cudaFree(ptr));
    return result > 0 ? 0 : 4;
}
