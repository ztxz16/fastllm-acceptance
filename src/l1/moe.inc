// Two selected experts per row, with a third expert that can be idle.
// IQ3 grid entry 0 and zero sign/scale codes decode to 4 * 0.25 * d.
// Each 256-wide output row has its own scale and the gate/up halves differ.
constexpr int width=256, experts=3, top=2;
float expertScale(int expert, bool down, int j) {
    float v=(1+expert)*(1+(j/128)%2)*(down ? .00390625f : (j<width ? .0078125f : .015625f));
    return v;
}
struct Weight : Data {
    Weight(DataType type, int expert, bool down) : Data(type, type==DATA_GGUF_FORMAT ? GGML_TYPE_IQ3_XXS : 0,
        {down?width:2*width,width}) {
        const int n=dims[0];
        dataDevice=CUDA;
        dataDeviceIds={0};
        blockM=type==NVFP4_BLOCK_16 ? 16 : 128;
        blockK=type==NVFP4_BLOCK_16 ? 1 : 128;
        const int row=type==FP8_E4M3 ? width : type==NVFP4_BLOCK_16 ? width/16*12 : sizeof(block_iq3_xxs);
        std::vector<unsigned char> bytes(n*row,0);
        for(int j=0;j<n;j++) {
            auto s=expertScale(expert,down,j);
            auto *data=bytes.data()+j*row;
            if(type==FP8_E4M3) {
                std::memset(data,0x38,row); // E4M3 +1
                if(j%128==0) for(int k=0;k<width/128;k++) scales.push_back(s);
            } else if(type==NVFP4_BLOCK_16) {
                for(int b=0;b<row;b+=12) {
                    std::memset(data+b,0x22,8); // E2M1 +1, +1
                    std::memcpy(data+b+8,&s,4);
                }
            } else {
                const half d=__float2half_rn(s);
                std::memcpy(data,&d,2);
            }
        }
        Allocate(false);
        require(cudaData && expansionBytes>=bytes.size(),"expert buffer too small");
        gpu(cudaMemcpy(cudaData,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
    }
};
void moe(DataType type, const char *name) {
    std::vector<std::unique_ptr<Weight>> owned;
    std::vector<Data*> matrices(2,nullptr);
    for(int e=0;e<experts;e++) for(int down=0;down<2;down++) {
        owned.emplace_back(new Weight(type,e,down));
        matrices.push_back(owned.back().get());
    }
    for(int rows:{1,2,4,8}) {
        const int tasks=rows*top;
        std::vector<int> ids(tasks),pos(tasks),tokens,starts(experts),counts(experts);
        Vec x(rows*width),scores(tasks),sortedScores,expected(x.size());
        for(int i=0;i<rows;i++) {
            float z=.0078125f*(i+1);
            for(int j=0;j<width;j++) x[i*width+j]=z;
            for(int k=0;k<top;k++) {
                int r=i*top+k, e=ids[r]=(i+k)%experts;
                scores[r]=k?.25f:.75f;
                float gate=0;
                for(int j=0;j<width;j++) {
                    float a=z*width*expertScale(e,false,j);
                    float b=z*width*expertScale(e,false,j+width);
                    gate+=silu(a)*b;
                }
                for(int j=0;j<width;j++) expected[i*width+j]+=scores[r]*gate*expertScale(e,true,j);
            }
        }
        for(int e=0;e<experts;e++) {
            starts[e]=tokens.size();
            for(int r=0;r<tasks;r++) if(ids[r]==e) {
                pos[r]=tokens.size();
                tokens.push_back(r/top);
                sortedScores.push_back(scores[r]);
                ++counts[e];
            }
        }
        std::printf("moe-%s-%d",name,rows);
        Tensor input(type==DATA_GGUF_FORMAT ? FLOAT32:FLOAT16,{rows,width},x);
        Tensor index(INT32,{rows,top}),score(FLOAT32,{rows,top},scores);
        gpu(cudaMemcpy(index.cudaData,ids.data(),tasks*sizeof(int),cudaMemcpyHostToDevice));
        auto deviceIds=static_cast<const int32_t*>(index.cudaData);
        auto deviceScores=static_cast<const float*>(score.cudaData);
        Data a,b,out;
        if(type==DATA_GGUF_FORMAT) {
            auto dispatch=[&]{ return Q4CudaMergeMOEGGUFResidentIndexed(input,a,b,out,matrices.data(),matrices.size(),
                deviceIds,deviceScores,top); };
            require(dispatch(),"GGUF dispatch");
            namespace p=flrt::paths;
            p::Recipe recipe{};
            Graph graph;
            {
                p::Capture c(recipe);
                graph.capture(dispatch,"KBatch");
            }
            if(rows>1) require(recipe.count[p::Iq3Batched]==1 && !recipe.count[p::PerExpert] &&
                !recipe.count[p::Indexed],"IQ3 did not use batched route");
            gpu(cudaMemset(out.cudaData,0xff,out.GetBytes()));
            graph.launch();
#ifdef QA_PERF
            graph.measure("moe-iq3-"+std::to_string(rows));
#endif
        } else {
            auto op=type==FP8_E4M3 ? Q4CudaHalfMergeMOEFP8E4M3GroupedIndexed : Q4CudaHalfMergeMOENVFP4GroupedIndexed;
            require(op(input,a,b,out,matrices.data(),matrices.size(),tokens.data(),sortedScores.data(),pos.data(),
                starts.data(),counts.data(),rows,top,tasks,*std::max_element(counts.begin(),counts.end()),
                width,width),"grouped dispatch");
        }
        same("y",values(out),expected,.0008f);
        std::puts(" PASS");
        if(type==DATA_GGUF_FORMAT) continue;

        // The grouped route above accepts host metadata. Decoding and small
        // verification batches use device-resident indices and scores instead.
        std::printf("indexed-%s-%d",name,rows);
        Data scratch, result;
        auto indexed = [&] {
            if(rows==1) {
                if(type==FP8_E4M3)
                    return Q4CudaHalfMergeMOEFP8E4M3Batch1Indexed(input,scratch,result,matrices.data(),
                        matrices.size(),deviceIds,deviceScores,top,width,width);
                return Q4CudaHalfMergeMOENVFP4Batch1Indexed(input,scratch,result,matrices.data(),
                    matrices.size(),deviceIds,deviceScores,top,width,width);
            }
            auto op=type==FP8_E4M3 ? Q4CudaHalfMergeMOEFP8E4M3SmallBatchIndexed :
                Q4CudaHalfMergeMOENVFP4SmallBatchIndexed;
            return op(input,scratch,result,matrices.data(),matrices.size(),
                      deviceIds,deviceScores,rows,top,width,width);
        };
        require(indexed(),"indexed dispatch");
        Graph graph;
        graph.capture(indexed,rows==1 ? "TopKDownReduceIndexed" : "SmallBatchTopKDownReduceIndexed");
        gpu(cudaMemset(result.cudaData,0xff,result.GetBytes()));
        graph.launch();
        same("y",values(result),expected,.0008f);
#ifdef QA_PERF
        graph.measure(std::string("indexed-")+name+"-"+std::to_string(rows));
#endif
        // A replay must read current scores, not the values at capture time.
        gpu(cudaMemset(score.cudaData,0,score.GetBytes()));
        graph.launch();
        same("zero",values(result),Vec(expected.size()),0.f);
        std::puts(" PASS");
    }
    if(type==DATA_GGUF_FORMAT) Q4CudaReleaseMoeGGUFResident(matrices[2]);
}
