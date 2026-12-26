// Reuse the native oracle, including a missing slot and shuffled routes.
    // The 75 target uses the engine's SIMT grouping fallback.
    const auto *map=routes;
    auto run=[&] {
#if QA_TARGET_SM >= 80
        GateMmaBatch<<<dim3(inter/32,n),512>>>(x,slots,w,scores,a,hidden,inter,stride,10,k,map,n);
        DownMmaBatch<<<dim3(hidden/16,n),256>>>(a,slots,w,out,hidden,inter,stride,down,map,n);
#else
        GateReuse<<<dim3(inter/32,n),512>>>(x,slots,w,scores,a,hidden,inter,stride,10,k,map,n,true);
        DownReuse<<<dim3(hidden/8,n),128>>>(a,slots,w,out,hidden,inter,stride,down,map,n,true);
#endif
    };
    std::string id="mxfp4-"+std::to_string(rows);
    qa::capture(id.c_str(),cudaStreamPerThread,run);
