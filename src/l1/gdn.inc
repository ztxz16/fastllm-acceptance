// Deterministic short sequence crossing a 64-token prefill tile.
constexpr int D=128;
constexpr float eps=1.e-6f, scale=.125f;
float rms(const float *x) {
    float sum=0;
    for(int j=0;j<D;++j) sum+=x[j]*x[j];
    return 1.f/std::sqrt(sum/D+eps);
}
void prefill() {
    constexpr int T=67, C=3*D, P=128;
    auto input=pattern(T*C,17), weights=pattern(C*4,3);
    Vec gates(T,-.25f), prob(T,.5f), norm(D,.125f);
    Tensor x(FLOAT16,{1,T,C},input), w(FLOAT32,{C,4},weights), gain(FLOAT32,{D},norm);
    Tensor alpha(FLOAT16,{1,T,1},gates), b(FLOAT16,{1,T,1},prob), state(FLOAT32,{1,C,4});
    Data q,k,v,g,beta,kb,vb;
    auto run=[&]{return Q4CudaGdnConvPostConvExactFloat16(x,w,state,gain,alpha,b,1,T,1,1,D,D,eps,scale,q,k,v,g,beta,kb,vb);};
    require(run(),"prefill dispatch");
    std::printf("gdn-prefill");
    Graph graph;
    graph.capture(run,"GdnConvPostConvExactHalf128Kernel");
    gpu(cudaMemset(state.cudaData,0,state.GetBytes()));
    graph.launch();
    Vec eq(P*D),ek(P*D),ekb(P*D),evb(P*D),eg(P),history(C*4);
    for (int t=0;t<T;++t) {
        Vec row(C);
        for (int i=0;i<C;i++) {
            float sum=0;
            for(int j=0;j<4;j++) if(t+j>=3) sum+=input[(t+j-3)*C+i]*weights[i*4+j];
            row[i]=__half2float(__float2half_rz(silu(sum)));
            if (t>=T-4) history[i*4+t-T+4]=input[t*C+i];
        }
        auto rq=rms(row.data()), rk=rms(row.data()+D);
        eg[t]=gates[t];
        for(int j=0;j<D;j++) {
            int p=t*D+j;
            eq[p]=fp16(row[j]*rq*norm[j])*scale;
            ek[p]=fp16(row[D+j]*rk*norm[j]);
            ekb[p]=ek[p]*prob[t];
            evb[p]=row[2*D+j]*prob[t];
        }
    }
    same("q",values(q),eq);
    same("k",values(k),ek);
    same("kBeta",values(kb),ekb);
    same("vBeta",values(vb),evb);
    same("g",values(g),eg,0);
    same("history",values(state),history,0);
#ifdef QA_PERF
    graph.measure("gdn-prefill");
#endif
    std::puts(" PASS");
}

// Independently compute the transposed [v,k] state, including FP16 rounding
// after every accepted token. Verify a prefix snapshot as well as the final state.
void recurrence(int rows) {
    constexpr int C=3*D;
    auto x=pattern(rows*C,72+rows), ba=pattern(2*rows,43), init=pattern(D*D,31,.0009765625f);
    Vec weight(D,.125f);
    Tensor conv(FLOAT16,{1,rows,C},x), raw(FLOAT16,{1,rows,2},ba), norm(FLOAT32,{D},weight);
    Tensor log(FLOAT32,{1}),bias(FLOAT32,{1}),state(FLOAT16,{1,1,D,D},init);
    state.isLinearAttentionTransposed=true;
    Data out,snapshot;
    Data *snap=&snapshot;
    auto run=[&] {
        if(rows==1) return Q4RecurrentGatedDeltaRuleFromConvBaTransposedFloat16(conv,raw,norm,log,bias,state,out,1,1,D,D,eps,scale);
        return Q4RecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16Snapshots(conv,raw,norm,log,bias,state,out,&snap,1,1,1,D,D,eps,scale);
    };
    require(run(),"recurrence dispatch");
    std::printf("gdn-%d",rows);
    Graph graph;
    graph.capture(run,rows==1?"GatedDeltaRuleBatchFromConvBaTransposed":"GatedDeltaRuleSequenceFromConvBaTransposed");
    Vec expected(rows*D),prefix,final=init;
    for(int t=0;t<rows;t++) {
        float *q=x.data()+t*C, *k=q+D, *v=k+D;
        float sq=rms(q), sk=rms(k), beta=1.f/(1.f+std::exp(-ba[2*t])), decay=1.f/(1.f+std::exp(ba[2*t+1]));
        for(int j=0;j<D;j++) {
            float *s=final.data()+j*D;
            float proj=0,dot=0;
            for(int i=0;i<D;i++) proj+=s[i]*decay*k[i]*sk*weight[i];
            float update=(v[j]-proj)*beta;
            for(int i=0;i<D;i++) {
                float next=s[i]*decay+k[i]*sk*weight[i]*update;
                dot+=next*q[i]*sq*weight[i]*scale;
                s[i]=fp16(next);
            }
            expected[t*D+j]=fp16(dot);
        }
        if(!t) prefix=final;
    }
    for(int rep=0;rep<2;rep++){
        state.write(init);
        gpu(cudaMemset(out.cudaData,0xff,out.GetBytes()));
        graph.launch();
        same("y",values(out),expected,.00015f);
        same("s",values(state),final,.00025f);
        if(rows>1) same("prefix",values(snapshot),prefix,.00025f);
    }
#ifdef QA_PERF
    graph.measure("gdn-"+std::to_string(rows));
#endif
    std::puts(" PASS");
}
