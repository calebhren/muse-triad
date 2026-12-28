static int ffn_test(const char* path){
    Model M(path);M.tmax=128;M.ctx=4096;M.embd=M.g.t("token_embd.weight").data;
    int layer=env("MG_VERIFY_LAYER")?atoi(env("MG_VERIFY_LAYER")):2;
    if(layer<0||layer>=NL)return 1;
    for(int c=0;c<3;c++)load_card(M,c,layer);
    tp_setup(M);Engine E(M);
    int ids[WMAX];for(int i=0;i<WMAX;i++)ids[i]=103+i*119+layer;

    auto med=[](double* a,int n){std::sort(a,a+n);return a[n/2];};
    for(int c=0;c<3;c++){
        CK(cudaSetDevice(c));auto &L=M.cards[c].L[0];
        size_t n=size_t(L.cap)*HD*L.nk;
        std::vector<unsigned short> h(n);
        unsigned st=42;
        for(auto ptr:{L.K,L.V}){
            for(auto& v:h){st=st*1664525u+1013904223u;v=(st>>16&0x83ffu)|0x3400u;}
            CK(cudaMemcpy(ptr,h.data(),2*n,cudaMemcpyHostToDevice));
        }
    }
    int pos=env("MG_TEST_POSITION")?atoi(env("MG_TEST_POSITION")):512;
    if(pos<0 || pos>2024)return 4;
    bool check=env("MG_CHECK_ONLY") && atoi(env("MG_CHECK_ONLY"));
    for(int T:{8,6,7,5}){
        E.set_emb(ids,T);
        using Cfg=std::array<int,4>;
        Cfg base={},selected={};
        for(int i=0;i<4;++i){selected[i]=E.tile[T][i];E.tile[T][i]=0;}
        auto run=[&](int count){
            double start=now_s();
            all3([&](int c){for(int j=0;j<count;j++)E.tp_window(c,pos,T);});
            return (now_s()-start)*1e6/count;
        };
        run(5);
        std::vector<float> ref(T*N),v(T*N);
        CK(cudaSetDevice(0));CK(cudaMemcpy(ref.data(),M.cards[0].x,v.size()*4,cudaMemcpyDeviceToHost));



        auto bench=[&](const Cfg& a,int n){
            for(int j=0;j<4;j++)E.tile[T][j]=a[j];
            run(2);double t=run(n);
            for(int c=0;c<3;c++){
                CK(cudaSetDevice(c));CK(cudaMemcpy(v.data(),M.cards[c].x,v.size()*4,cudaMemcpyDeviceToHost));
                if(memcmp(v.data(),ref.data(),v.size()*4)||!std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);}))
                    throw std::runtime_error("residual mismatch");
            }
            return t;
        };
        auto sweep=[&](std::vector<Cfg> choices,int reps,int n,int phase){
            size_t count=choices.size();
            std::vector<std::array<double,9>> samples(count);
            for(int r=0;r<reps;r++)for(size_t j=0;j<count;j++){
                int i=((r&1)?count-1-j:j);
                i=(i+17*(r/2))%count;
                samples[i][r]=bench(choices[i],n);
            }
            std::vector<std::pair<double,Cfg>> ranks;
            for(size_t i=0;i<count;i++){
                auto a=choices[i];double t=med(samples[i].data(),reps);
                printf("tile %d %d %d %d %d %d %d %d %d %.3f\n",layer,pos,T,phase,int(i),a[0],a[1],a[2],a[3],t);
                ranks.emplace_back(t,a);
            }
            fflush(stdout);std::sort(ranks.begin(),ranks.end());return ranks;
        };
        if(check){sweep({base,selected},9,32,9);continue;}
        std::vector<Cfg> opts={base};
        for(int j=1;j<=8;j++)for(int b=(j<=4?6:3);b<=(j<=4?16:10);++b){
            int a=j*100+b;opts.push_back({a,a,a,a});
        }
        auto ranks=sweep(opts,3,10,0);
        std::vector<Cfg> finals={base};
        for(int j=0;j<4;j++)finals.push_back(ranks[j].second);
        Cfg best=ranks.front().second;
        for(int j:{2,3,0,1}){
            opts={best};int code=best[0]?best[0]/100:ranks[1].second[0]/100;
            if(!code)code=6;
            for(int b=(code<=4?5:3);b<=(code<=4?16:10);++b){
                Cfg a=best;a[j]=code*100+b;if(a!=best)opts.push_back(a);
            }
            auto rank=sweep(opts,3,15,j+1);best=rank.front().second;
            finals.push_back(best);
        }
        sweep(finals,7,21,5);
    }
    return 0;
}
