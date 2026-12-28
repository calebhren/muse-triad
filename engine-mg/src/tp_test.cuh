static int layer_test(const char* path) {
    int il=env("MG_TEST_LAYER")?std::atoi(env("MG_TEST_LAYER")):2;
    if(il<0 || il>=NL || !g_il) return 2;
    Model base(path),tp(path);
    base.tp=false;
    for(Model* m:{&base,&tp}) {
        m->ctx=2048; m->tmax=1024;
        m->embd=m->g.t("token_embd.weight").data;
        for(int c=0;c<(m->tp?3:2);c++) load_card(*m,c,il);
    }
    setup_xch(base);
    tp_setup(tp);
    Engine A(base),B(tp);
    for(int c=0;c<3;c++){
        auto& K=tp.cards[c];
        char pci[32]; CK(cudaDeviceGetPCIBusId(pci,sizeof(pci),c));
        printf("rank=%d bus=%s q=%d kv=%d ffn=%d total_MiB=%.1f\n",c,pci,K.L[0].qh,K.L[0].nk,K.L[0].fd.nb*QK,(K.vram+base.cards[c].vram)/1048576.);
    }
    std::vector<int> ids(tp.tmax);
    for(int i=0;i<tp.tmax;i++) ids[i]=(197*i+313)%VOCAB;
    bool quick=env("MG_TEST_QUICK");
    for(int n:{1,2,3,4,5,6,7,8,9,31,64,129,336,512,777,1024}) {
        if(quick && n!=1 && n!=4 && n!=8 && n!=336 && n!=1024) continue;
        A.set_emb(ids.data(),n); B.set_emb(ids.data(),n);
        std::vector<float> ref(size_t(n)*N),target(ref.size()),got(ref.size());
        int reps=quick?1:(n<=8?32:n<256?4:2);
        double tm[2]={};
        for(int run:{0,1,1,0}) {
            auto go=[&](int r) {
                auto f=[&](int c){
                    for(int i=0;i<r;++i) {
                        if(run){ if(n<=WMAX) B.tp_window(c,0,n); else B.tp_prefill(c,0,n,n); }
                        else { if(n<=WMAX) A.window(c,0,n); else A.forward(c,0,n,n); }
                    }
                };
                if(run) all3(f); else g_pool.both(f);
            };
            go(1);
            bool initial=tm[run]==0;
            double t=now_s(); go(reps); tm[run]+=(now_s()-t)*5e5/reps;
            for(int c=0;c<2+run;c++){
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(got.data(),(run?tp:base).cards[c].x,got.size()*4,cudaMemcpyDeviceToHost));
                auto& own=run?target:ref;
                if(initial && !c) own=got;
                if(memcmp(own.data(),got.data(),got.size()*4) ||
                    !std::all_of(got.begin(),got.end(),[](float x){return std::isfinite(x);})) {
                    fprintf(stderr,"FAIL divergent or nonfinite n=%d run=%d c=%d\n",n,run,c);
                    return 3;
                }
            }
        }
        double r=0,d=0,peak=0,prod=0,g=0;
        for(size_t i=0;i<ref.size();i++){
            double a=ref[i],b=target[i],e=a-b;
            r+=a*a;d+=e*e;peak=std::max(peak,fabs(e));prod+=a*b;g+=b*b;
        }
        printf("layer=%d n=%d rank_equal=%zu rel_l2=%.7g peak=%.7g cos=%.10f two_us=%.2f three_us=%.2f ratio=%.4f\n",
            il,n,ref.size(),sqrt(d/r),peak,prod/sqrt(r*g),tm[0],tm[1],tm[0]/tm[1]);
        fflush(stdout);
        if(!(d<1e-4*r)) return 4;
    }
    return 0;
}
