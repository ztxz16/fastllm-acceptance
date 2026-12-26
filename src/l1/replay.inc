// Two miniature recurrent layers share verification workspace for every width.
// The final output of the first layer supplies the V projection of the next.
// Compare chunked replay and prefix reuse with a scalar recurrence.
void strictReplay() {
    constexpr int C=3*D, T=8, S=D*D;
    auto activations=pattern(T*C,119);
    Tensor x(FLOAT16,{1,T,C},activations), ba(FLOAT16,{1,T,2},pattern(T*2,5)),
        norm(FLOAT32,{D},Vec(D,.125f)), unit(FLOAT32,{1});
    Tensor h0(FLOAT16,{1,1,D,D}),h1(FLOAT16,{1,1,D,D});
    h0.isLinearAttentionTransposed=h1.isLinearAttentionTransposed=true;
    Tensor middle(FLOAT16,{1,T,C},pattern(T*C,144));
    Data a,b;
    Graph graphs[T];
    std::printf("strict-replay");
    // Allocate maximum output capacity first, then capture smaller views.
    const auto stream=cudaStreamPerThread;
    for(int r=T;r>=1;r--) {
        x.Resize({1,r,C});
        middle.Resize({1,r,C});
        ba.Resize({1,r,2});
        auto step=[&](Data &in, Data &state, Data &out) {
            if(r==1) return Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16(
                in,ba,norm,unit,unit,state,out,1,1,D,D,eps,scale);
            return Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16(
                in,ba,norm,unit,unit,state,out,1,1,D,D,eps,scale);
        };
        auto run=[&]{
            if(!step(x,h0,a)) return false;
            gpu(cudaMemcpy2DAsync((half*)middle.cudaData+2*D,C*sizeof(half),a.cudaData,D*sizeof(half),
                                  D*sizeof(half),r,cudaMemcpyDeviceToDevice,stream));
            return step(middle,h1,b);
        };
        require(run(),"stacked recurrence dispatch");
        graphs[r-1].capture(run,"GatedDeltaRule");
        graphs[r-1].launch();
    }
#ifdef QA_PERF
    // Fixed two-layer recurrent workload. Timing is per request, not per
    // graph. The 64-row prompt consists of eight 8-row chunks.
    graphs[7].measure("mini-prefill-64",8);
    graphs[0].measure("mini-decode-1");
    graphs[3].measure("mini-verify-4");
#endif
    auto u=pattern(T*C,144), gates=pattern(2*T,5);
    Vec s0(S),s1(S);
    auto cpu=[&](const float *in, int t, Vec &s) {
        Vec result(D);
        const float sq=rms(in), sk=rms(in+D);
        const float beta=1.f/(1.f+std::exp(-gates[2*t]));
        const float decay=1.f/(1.f+std::exp(gates[2*t+1]));
        for(int j=0;j<D;j++) {
            float *row=s.data()+j*D;
            float dot=0;
            for(int i=0;i<D;i++) dot+=row[i]*decay*in[D+i]*sk*.125f;
            float delta=(in[2*D+j]-dot)*beta;
            for(int i=0;i<D;i++){
                float z=row[i]*decay+delta*in[D+i]*sk*.125f;
                result[j]+=z*in[i]*sq*.125f*scale;
                row[i]=fp16(z);
            }
            result[j]=fp16(result[j]);
        }
        return result;
    };
    constexpr int steps[]={8,1,4,3,6,2,5,7,1,8};
    Vec reference;
    for(int r:steps) for(int t=0;t<r;++t) {
        auto z=cpu(activations.data()+t*C,t,s0);
        std::copy(z.begin(),z.end(),u.data()+t*C+2*D);
        auto y=cpu(u.data()+t*C,t,s1);
        reference.insert(reference.end(),y.begin(),y.end());
    }
    // Store a state checkpoint after the first eight rows. Reuse it instead of
    // executing the first graph when starting the second sequence.
    Tensor saved(FLOAT16,{2,S});
    auto checkpoint=[&](bool restore) {
        for(int layer=0;layer<2;layer++){
            void *src=layer?h1.cudaData:h0.cudaData;
            void *dst=(half*)saved.cudaData+layer*S;
            if(restore) std::swap(src,dst);
            gpu(cudaMemcpyAsync(dst,src,S*sizeof(half),cudaMemcpyDeviceToDevice,stream));
        }
    };
    std::vector<half> result(reference.size()), final(2*S);
    Vec expected=s0;
    expected.insert(expected.end(),s1.begin(),s1.end());
    // Use a child-process lifetime for the irreversible memory seal. This
    // function runs last; all application allocations must already be finished.
    fastq4::memory::sealStrict();
    if(!fastq4::memory::strict()) std::_Exit(2);
    for(int round=0;round<2;round++) {
        gpu(cudaMemsetAsync(h0.cudaData,0,S*2,stream));
        gpu(cudaMemsetAsync(h1.cudaData,0,S*2,stream));
        size_t offset=0;
        if(round) checkpoint(true);
        for(int r:steps) {
            if(!round || offset) {
                graphs[r-1].launch();
                gpu(cudaMemcpy(result.data()+offset,b.cudaData,r*D*2,cudaMemcpyDeviceToHost));
                if(!offset) checkpoint(false);
            }
            offset+=r*D;
        }
        gpu(cudaMemcpy(final.data(),h0.cudaData,S*2,cudaMemcpyDeviceToHost));
        gpu(cudaMemcpy(final.data()+S,h1.cudaData,S*2,cudaMemcpyDeviceToHost));
        for(size_t j=round?T*D:0;j<reference.size();j++)
            if(!(std::abs(float(result[j])-reference[j])<.00015f)) std::_Exit(3);
        for(size_t j=0;j<final.size();j++)
            if(!(std::abs(float(final[j])-expected[j])<.00025f)) std::_Exit(4);
    }
    if(fastq4::memory::stats().denied) std::_Exit(5);
    std::puts(" sealed=1 replays=19 denied=0 PASS");
#ifdef QA_PERF
    std::puts("QA_DONE");
#endif
    std::puts("L1_DONE");
    std::_Exit(0);
}
