// The fixture supplies independently audited CPU hashes for 256 BF16 results.
// Repeat each quantized row to exercise a contiguous 128-column projection.
int main() {
    using namespace fastmuse;
    constexpr int cols=128;
    Device d{};
    GPU(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking));
    uint8_t *w;
    B *x,*y;
    GPU(cudaMalloc(&w,cols*1024));
    GPU(cudaMalloc(&x,K*K*sizeof(B)));
    GPU(cudaMalloc(&y,K*cols*sizeof(B)));
    std::vector<B> id(K*K,B(0.f));
    for(int i=0;i<K;++i) id[i*K+i]=B(1.f);
    GPU(cudaMemcpy(x,id.data(),K*K*sizeof(B),cudaMemcpyHostToDevice));
    for (auto &item:cases) {
        if(item.type!=Q4_K && item.type!=IQ3_XXS) continue;
        size_t pitch=rowBytes(item.type,K);
        std::vector<uint8_t> src(cols*pitch,0);
        for(int i=0;i<cols;++i) fill(src.data()+i*pitch,item.type);
        GPU(cudaMemcpy(w,src.data(),src.size(),cudaMemcpyHostToDevice));
        d.gg.parts.clear();
        d.gg.parts.emplace(w,GGPart{item.type,cols,K});
        for(int rows:{1,4,32,256}){
            auto run=[&](int r) {
                if(!ggLinear(d,w,x+r*K,y+r*cols,rows,cols,K))
                    throw std::runtime_error("GGUF projection dispatch failed");
            };
            std::string key=(item.type==Q4_K?"q4k-":"iq3-")+std::to_string(rows);
            qa::capture(key.c_str(),d.stream,[&]{run(0);});
            for(int r=rows;r<K;r+=rows) run(r);
            GPU(cudaStreamSynchronize(d.stream));
            std::vector<uint16_t> out(K*cols);
            GPU(cudaMemcpy(out.data(),y,out.size()*2,cudaMemcpyDeviceToHost));
            bool halfTile=FASTMUSE_SM==75 && (rows==K || (rows==32 && item.type!=Q4_K));
            for(int i=0;i<cols;++i)
                if(checksum(out.data()+i,cols)!=(halfTile?item.fp16Hash:item.hash)) return 2;
        }
    }
    GPU(cudaFree(w));GPU(cudaFree(x));GPU(cudaFree(y));GPU(cudaStreamDestroy(d.stream));
    std::puts("QA_DONE");
}
