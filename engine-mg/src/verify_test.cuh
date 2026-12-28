// Verify candidate arithmetic on real weights, then select using the median
// of three measurements. A configuration is shared by all three GPUs.
static int verify_test(const char* path) {
    Model M(path); M.tmax=128; M.ctx=65536; M.embd=M.g.t("token_embd.weight").data;
    int layer=env("MG_VERIFY_LAYER")?atoi(env("MG_VERIFY_LAYER")):2;
    if(layer<0||layer>=NL)return 1;
    for(int c=0;c<3;c++) load_card(M,c,layer);
    tp_setup(M);
    Engine E(M);
    auto median=[](double* a){std::sort(a,a+3);return a[1];};
    int ids[WMAX];for(int i=0;i<WMAX;i++)ids[i]=103+i*119;

    // Seed a bounded, nonzero KV history. Real weights and embeddings.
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
    for(int pos:{136,336,602,705,999,1140,1272,1520,2024,3076,8090,14328,16639,54008})for(int T:{2,3,4,8,1,5,6,7}){
        const auto& A=M.cards[0].L[0];
        int win=A.swa?M.swa_window:0;
        if(win && pos>3076)continue;
        int G=E.tiles_of(pos,win);
        int S=(pos+T-1)/(G*WT)-(win?std::max(0,pos-win+1)/(G*WT):0)+1;
        int bucket=E.atbucket(S);
        E.set_emb(ids,T);
        size_t ne=size_t(T)*N;
        std::vector<float> ref(ne),copy(ne);
        std::vector<float> att[3];
        auto check=[&](bool first){
            for(int c=0;c<3;c++){
                CK(cudaSetDevice(c));auto &K=M.cards[c];
                CK(cudaMemcpy(copy.data(),K.x,ne*4,cudaMemcpyDeviceToHost));
                if(!c && first)ref=copy;
                if(memcmp(ref.data(),copy.data(),ne*4)||!std::all_of(copy.begin(),copy.end(),[](float v){return std::isfinite(v);}))return false;
                size_t size=size_t(T)*HD*K.L[0].qh;
                CK(cudaMemcpy(copy.data(),K.o,size*4,cudaMemcpyDeviceToHost));
                if(first)att[c]=copy;
                if(memcmp(att[c].data(),copy.data(),size*4))return false;
            }
            return true;
        };
        auto layer_run=[&](int reps){
            double t=now_s();
            all3([&](int c){for(int i=0;i<reps;i++) E.tp_window(c,pos,T);});
            return (now_s()-t)*1e6/reps;
        };
        auto att_run=[&](int reps){
            double t=now_s();
            all3([&](int c){
                CK(cudaSetDevice(c));auto &K=M.cards[c];
                for(int i=0;i<reps;i++)E.tp_attn(K,K.L[0],pos,T,win,1.f/sqrtf(float(HD)));
                CK(cudaStreamSynchronize(K.st));
            });
            return (now_s()-t)*1e6/reps;
        };
        E.atmode[bucket][T]=0;
        layer_run(3);
        if(!check(true))return 3;
        double times[4][3]={};
        for(int r=0;r<3;r++)for(int j=0;j<4;j++){
            int i=(j+r)%4;
            E.atmode[bucket][T]=i;
            layer_run(1);
            times[i][r]=att_run(pos>8000?24:64);
            if(!check(false)){fprintf(stderr,"FAIL pos=%d T=%d mode=%d\n",pos,T,i);return 5;}
        }
        int best=0;double low=median(times[0])*.96;
        for(int i=1;i<4;i++)if(median(times[i])<low){low=times[i][1];best=i;}
        double lt[2][3]={};
        for(int r=0;r<3;r++)for(int j=0;j<2;j++){
            int i=(j+r)%2;
            E.atmode[bucket][T]=i?best:0;
            lt[i][r]=layer_run(10);
        }
        printf("layer=%d pos=%d S=%d bucket=%d t=%d p0=%.3f p1=%.3f p2=%.3f p3=%.3f best=%d base=%.2f selected=%.2f\n",
            layer,pos,S,bucket,T,times[0][1],times[1][1],times[2][1],times[3][1],best,median(lt[0]),median(lt[1]));
        E.atmode[bucket][T]=0;fflush(stdout);
    }
    return 0;
}
