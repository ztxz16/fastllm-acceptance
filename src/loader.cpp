// Use one CUDA context for a batch of isolated test modules. Keep every
// module mapped until process exit, including its CUDA registration callbacks.
#include <cstdio>
#include <dlfcn.h>

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        void *lib = dlopen(argv[i], RTLD_NOW | RTLD_LOCAL);
        auto run = lib ? reinterpret_cast<int (*)()>(dlsym(lib, "acceptance_probe")) : nullptr;
        if (!run) {
            std::fprintf(stderr, "%s: %s\n", argv[i], dlerror());
            return 1;
        }
        int result = run();
        if (result != 0) {
            std::fprintf(stderr, "Failed module %s (status %d)\n", argv[i], result);
            return 1;
        }
        std::puts("END_PROBE");
        std::fflush(stdout);
    }
    return argc < 2;
}
