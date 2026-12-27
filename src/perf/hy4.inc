int main() try {
    // Check the same kernels against the original independent references first.
    checkResidualDot();
    checkHyperDot();
    checkRouter();
    cudaStream_t stream;
    GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    constexpr int rows = 37;
    Buffer<B> h(rows * 4 * Hidden), y(8 * Hidden), shared(8 * Hidden), gamma(Hidden);
    Buffer<float> weights(8 * 4 * Hidden), post(8 * 4), tmp(rows * 216), scores(8 * Experts), bias(Experts);
    Buffer<Task> tasks(8);
    std::fill_n(h.ptr, rows * 4 * Hidden, encodeB(0.5f));
    std::fill_n(y.ptr, 8 * Hidden, encodeB(0.25f));
    std::fill_n(shared.ptr, 8 * Hidden, encodeB(0.5f));
    std::fill_n(gamma.ptr, Hidden, encodeB(1.f));
    std::fill_n(weights.ptr, 8 * 4 * Hidden, 0.25f);
    std::fill_n(post.ptr, 8 * 4, 0.125f);
    for (int i = 0; i < 8 * Experts; ++i) scores[i] = float(i % Experts + 1) / Experts;
    std::fill_n(bias.ptr, Experts, 0.f);
    HC hc{};
    hc.fn = weights.ptr;
    hc.post = gamma.ptr;
    for (int n : {1, 8}) {
        qa::capture(n == 1 ? "residual-1" : "residual-8", stream, [&] {
            residualDot<<<dim3(24, n), 768, 0, stream>>>(hc, h.ptr, y.ptr, shared.ptr, post.ptr, weights.ptr, tmp.ptr);
        });
    }
    qa::capture("ihc-37", stream, [&] {
        hyperDotTile<<<dim3(24, (rows + 7) / 8), 128, 0, stream>>>(hc, h.ptr, tmp.ptr, rows);
    });
    qa::capture("router-8", stream, [&] {
        topRoutes<<<8, 256, 0, stream>>>(scores.ptr, bias.ptr, tasks.ptr);
    });
    GPU(cudaStreamDestroy(stream));
    std::puts("QA_DONE");
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
