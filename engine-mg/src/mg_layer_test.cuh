// Unprivileged, low-memory diagnostic. Same captured weights, embeddings,
// attention, stream waits, FFN and joins as inference. No vocabulary/head.
static int layer_test(const char* path) {
    Model M(path);
    M.ctx=2048; M.tmax=1024;
    M.embd=M.g.t("token_embd.weight").data;
    int il=env("MG_TEST_LAYER")?std::atoi(env("MG_TEST_LAYER")):2;
    if(il<0 || il>=NL) return 2;
    Mat base[REF_RANKS],split[REF_RANKS];
    auto prefix="blk."+std::to_string(il)+".ffn_";
    auto& g=M.g.t(prefix+"gate.weight");
    auto& u=M.g.t(prefix+"up.weight");
    for(int c=0;c<REF_RANKS;c++) {
        load_card(M,c,il);
        auto& K=M.cards[c];
        base[c]=K.L[0].gu;
        K.L[0].gu=split[c]=gu_shard(K,g,u,c);
    }
    Third third;
    M.third=&third;
    third_init(M,1,il);
    setup_xch(M);
    Engine E(M);
    for(int c=0;c<3;++c) {
        CK(cudaSetDevice(c));
        char pci[32]; CK(cudaDeviceGetPCIBusId(pci,sizeof(pci),c));
        std::printf("layer-test device %d %s allocated %.1f MiB\n",c,pci,
            (c==2?third.card:M.cards[c]).vram/1048576.);
    }
    bool quick = env("MG_TEST_QUICK");
    std::vector<int> ids(M.tmax);
    for(int i=0;i<M.tmax;++i) ids[i]=(197*i+313)%VOCAB;
    for(int n:{1,2,3,4,5,6,7,8,9,31,64,129,336,512,777,1024}) {
        if(quick && n!=1 && n!=4 && n!=8 && n!=336 && n!=1024) continue;
        E.set_emb(ids.data(),n);
        std::vector<float> ref(size_t(n)*N),got(ref.size());
        int reps=quick?1:(n<=8?32:n<256?4:2);
        double tm[2]={};
        for(int run:{0,1,1,0}) {
            M.third=run?&third:nullptr;
            for(int c=0;c<REF_RANKS;c++) M.cards[c].L[0].gu=(run?split:base)[c];
            auto go=[&](int r) {
                g_pool.both([&](int c){
                    for(int i=0;i<r;++i) {
                        if(n<=WMAX) E.window(c,0,n);
                        else E.forward(c,0,n,n);
                    }
                });
            };
            go(1);
            double t=now_s(); go(reps); tm[run]+=(now_s()-t)*5e5/reps;
            for(int c=0;c<REF_RANKS;c++) {
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(got.data(),M.cards[c].x,got.size()*4,cudaMemcpyDeviceToHost));
                if(!run && !c && tm[1]==0) ref=got;
                if(std::memcmp(ref.data(),got.data(),ref.size()*4) ||
                   !std::all_of(got.begin(),got.end(),[](float x){return std::isfinite(x);})) {
                    size_t mismatches=0;
                    for(size_t i=0;i<got.size();++i) mismatches+=got[i]!=ref[i];
                    std::fprintf(stderr,"FAIL n=%d mode=%d c=%d unequal=%zu\n",n,run,c,mismatches);
                    return 3;
                }
            }
        }
        std::printf("layer=%d n=%d fp32_equal=%zu two_us=%.2f three_us=%.2f ratio=%.4f\n",
                    il,n,ref.size(),tm[0],tm[1],tm[0]/tm[1]);
        std::fflush(stdout);
    }
    return 0;
}
