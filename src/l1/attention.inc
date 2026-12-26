// Score independent 4-token blocks using one active coordinate per head.
// Integer scores avoid accidental boundary ties in split-key implementations.
void qsa(int length) {
    constexpr int T=4,H=4, budget=2048;
    int blocks=length/4, first=length-T;
    Vec x(T*H*D), table(blocks*D);
    for(int i=0;i<blocks;i++) {
        const int score=(i*7919)%blocks+1;
        table[i*D]=float(score);
        table[i*D+1]=float(blocks+1-score);
    }
    for(int t=0;t<T;t++) x[t*H*D+(t&1)]=1;
    Tensor q(FLOAT16,{T,H,D},x),keys(FLOAT32,{blocks,D},table),out(INT32,{T,budget+3});
    auto run=[&]{return Q4CudaQwen4QSASelect(q,keys,out,length,H,D,budget,4,first);};
    require(run(),"QSA dispatch");
    std::printf("qsa-%d",length);
    Graph graph;
    graph.capture(run,blocks>8192?"QSARadixSelectStreamFusedKernel":"QSARadixSelectCompactRegFusedKernel");
#ifdef QA_PERF
    graph.measure("qsa-"+std::to_string(length));
#endif
    gpu(cudaMemset(out.cudaData,0xff,out.GetBytes()));
    graph.launch();
    auto indices=download<int>(out);
    for(int t=0;t<T;t++) {
        int visible=first+t+1, full=visible/4;
        std::vector<int> chosen(full);
        std::iota(chosen.begin(),chosen.end(),0);
        std::partial_sort(chosen.begin(),chosen.begin()+budget/4,chosen.end(),[&](int a,int b){
            return table[a*D+(t&1)]>table[b*D+(t&1)];
        });
        std::sort(chosen.begin(),chosen.begin()+budget/4);
        for(int j=0;j<budget+3;j++) {
            const int want=j<budget ? 4*chosen[j/4]+j%4 : j-budget<visible%4 ? full*4+j-budget : -1;
            const int actual=indices[t*(budget+3)+j];
            require(actual==want,"QSA row "+std::to_string(t)+" col "+std::to_string(j)+": "+
                 std::to_string(actual)+" != "+std::to_string(want));
        }
    }
    std::puts(" PASS");
}

void attention(int rows) {
#ifdef QA_PERF
    constexpr int heads=2,past=8192,window=8192;
#else
    constexpr int heads=2,past=311,window=143;
#endif
    const int tokens=past+rows, live=rows-1;
    auto q=pattern(heads*rows*D,39), k=pattern(tokens*D,72),v=pattern(tokens*D,117);
    Tensor query(FLOAT16,{heads,rows,D},q), key(FLOAT16,{1,tokens,D},k), value(FLOAT16,{1,tokens,D},v);
    Tensor out(FLOAT16,query.dims);
    auto run=[&]{return Q4CudaDFlashAttention(query,key,value,out,heads,scale,live,window);};
    require(run(),"DFlash attention dispatch");
    std::printf("attention-%d",rows);
    Graph graph;
#if defined(QA_PERF) && QA_TARGET_SM < 75
    graph.capture(run,"SoftmaxKernelInner1");
#else
    graph.capture(run,"SinglePrefillWithKVCacheKernel");
#endif
    Vec ref(q.size());
    for(int h=0;h<heads;h++) for(int t=0;t<rows;t++) {
        int off=(h*rows+t)*D;
        Vec row(tokens);
        float sum=0;
        for(int j=past+t-window+1;j<past+live;j++) {
            float dot=0;
            for(int i=0;i<D;i++) dot+=q[off+i]*k[j*D+i];
            sum+=row[j]=std::exp(dot*scale);
        }
        for(int j=0;j<tokens;j++) for(int i=0;i<D;i++) ref[off+i]+=row[j]*v[j*D+i]/sum;
    }
    gpu(cudaMemset(out.cudaData,0xff,out.GetBytes()));
    graph.launch();
    same("softmax",values(out),ref,.0003f);
#ifdef QA_PERF
    graph.measure("attention-"+std::to_string(rows));
#endif
    std::puts(" PASS");
}

// Resolve a sequence of changing selections against a four-slot cache.
// Inspect the physical bytes as well as the counters, with a masked tail.
void sparse() {
    flrt::kv::KvMemSparseConfig cfg;
    cfg.maxTokens=128;
    cfg.residentTokens=cfg.maxSelected=4;
    cfg.keyRowBytes=cfg.valueRowBytes=16;
    flrt::kv::KvMemSparseCache cache(cfg);
    for(int j=0;j<4*cfg.maxTokens;j++) {
        static_cast<int*>(cache.HostKey(0))[j]=j+17;
        static_cast<int*>(cache.HostValue(0))[j]=10000-j;
    }
    Tensor request(INT32,{1}),len(INT32,{1}),indices(INT32,{4});
    const int length=cfg.maxTokens;
    gpu(cudaMemcpy(len.cudaData,&length,4,cudaMemcpyHostToDevice));
    const auto stream=cudaStreamPerThread;
    cache.Reset(0,stream);
    cache.ClearErrors(stream);
    std::printf("sparse-kv");
    Graph graph;
    graph.capture([&]{
        cache.Resolve((int*)request.cudaData,(int*)len.cudaData,(int*)indices.cudaData,nullptr,1,stream);
        return true;
    },"PlanResidentCount");
    const int groups[][4]={{1,2,3,4},{4,3,1,2},{7,2,8,128},{7,7,11,-1}};
    for(auto &row:groups) {
        gpu(cudaMemcpy(indices.cudaData,row,sizeof(row),cudaMemcpyHostToDevice));
        graph.launch();
        int slots[4];
        const int *ptr[2];
        gpu(cudaMemcpy(slots,cache.Indices(),sizeof(slots),cudaMemcpyDeviceToHost));
        gpu(cudaMemcpy(ptr,cache.CachePointers(),sizeof(ptr),cudaMemcpyDeviceToHost));
        for(int s=0;s<4;s++) {
            if(row[s]<0 || row[s]>=length) {
                require(slots[s]==-1,"masked KV");
                continue;
            }
            require(slots[s]>=0 && slots[s]<4,"physical KV slot");
            for(int part=0;part<2;part++) {
                int copy[4];
                gpu(cudaMemcpy(copy,ptr[part]+slots[s]*4,sizeof(copy),cudaMemcpyDeviceToHost));
                for(int j=0;j<4;j++) {
                    const int pos=row[s]*4+j;
                    require(copy[j]==(part ? 10000-pos : pos+17),"sparse KV payload");
                }
            }
        }
    }
    flrt::kv::KvMemSparseStats stats{};
    unsigned errors=0;
    gpu(cudaMemcpy(&errors,cache.DeviceErrors(),sizeof(errors),cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(&stats,cache.DeviceStats(),sizeof(stats),cudaMemcpyDeviceToHost));
    std::printf(" hits=%llu misses=%llu evictions=%llu",stats.hits,stats.misses,stats.evictions);
    require(!errors && stats.hits==6 && stats.misses==7 && stats.evictions==3 && stats.copiedBytes==7*32,
            "KV accounting");
    std::puts(" PASS");
}
