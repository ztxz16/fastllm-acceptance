#include <algorithm>
#include <cassert>
#include <cstdio>
#include <functional>
#include <numeric>
#include <vector>
#ifdef L1_NANO
#include "src/adaptive_draft.h"
#else
#include "engine/include/utils/adaptive_draft.h"
#endif

int main() {
#ifdef L1_NANO
    using namespace fastnano;
    for (int batch = 1; batch <= MaxDecodeBatch; ++batch) {
        BatchDraft p(batch);
        float peaks[MaxDecodeBatch]{};
        for (int i = 0; i < batch; ++i) peaks[i] = 1.f - float(i) / batch;
        if (p.extend(0, peaks)) p.extend(1, peaks);
        const int total = std::accumulate(p.lengths, p.lengths + batch, 0);
        assert(total > 0 && total + batch <= BatchDraft::maxRows(batch));
        assert(std::is_sorted(p.lengths, p.lengths + batch, std::greater<int>()));
        assert(p.lengths[0] <= BatchDraft::maxDepth(batch));
        assert(total <= BatchDraft::rollbackRows(batch, 3));
        if (batch > BatchDraft::SmallLanes) assert(total + batch == BatchDraft::maxRows(batch));
    }
    AdaptiveDraftWindow w;
    w.Reset(3);
    for (int n = 1; n <= MaxUniformDraftBatch; ++n) {
        assert(w.BlockWidth(n, 3, [](int, int){return 1.f;}) == 3);
        assert(w.BlockWidth(n, 3, [](int, int j){return j ? .001f : 1.f;}) == 1);
    }
    std::puts("PASS fastnano batch 1..64");
#else
    for (int depth=2; depth<=7; ++depth) {
        for (bool tp : {false, true}) {
            fastllm::AdaptiveDraftWindow w;
            w.Reset(depth, tp);
            assert(w.BlockWidth(1, depth, [](int, int){return 1.f;}) == depth);
            int seen = 0;
            assert(w.BlockWidth(1, depth, [&](int, int i){++seen; return i ? .001f : 1.f;}) == 1);
            assert(seen == 2);
            auto width = w.BlockWidth(1, 2, [](int, int i){return i ? .15f : 1.f;});
            assert(width == (tp ? 1 : 2));
            for (int cap=1;cap<=depth;cap++) {
                int n=w.BlockWidth(1,cap,[](int,int){return 1.f;});
                assert(n==cap);
            }
        }
    }
    std::puts("PASS dspark hybrid TP 2..7");
#endif
}
