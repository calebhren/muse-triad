// Real output weights + five DFlash layers, without loading the full target.
static int d3_test(const char* path,const char* draft) {
    Model M(path);
    M.ctx=4096; M.tmax=256; M.embd=M.g.t("token_embd.weight").data;
    Engine E(M);
    std::vector<int> ids(WMAX); for(int i=0;i<WMAX;i++) ids[i]=1200+37*i;
    E.set_emb(ids.data(),WMAX);
    for(int c=0;c<VR;c++){
        load_card(M,c,2);
        auto& K=M.cards[c];
        K.out=up_rows(K,M.g.t("output.weight"),vbase(c),vrows(c));
        CK(cudaMemcpy(K.xa,E.hemb,size_t(WMAX)*N*4,cudaMemcpyHostToDevice));
    }
    tp_setup(M);
    Drafter D(M,E,draft);
    std::vector<float> rows(size_t(WMAX)*D2FC);
    for(size_t i=0;i<rows.size();i++)rows[i]=E.hemb[(i+i/N*193)%(WMAX*N)];
    std::vector<__half> features(size_t(M.tmax)*D2FC);
    for(size_t i=0;i<features.size();i++) features[i]=__float2half(rows[i%rows.size()]);
    for(int c=0;c<VR;c++){
        CK(cudaSetDevice(c));
        auto& K=M.cards[c];
        CK(cudaMemcpy(K.wfeat,rows.data(),rows.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(K.rfeat,features.data(),features.size()*2,cudaMemcpyHostToDevice));
    }
    D.all=true; D.own_rows=false;


    if(env("FLOW_TEST")){
        auto profile=[&](int R,int pos){
            D.rewound(0);
            for(int i=0;i<pos;i+=256) D.after_chunk(i,std::min(256,pos-i),pos);
            D.R=R;const int k=R-1;int guess[8],ref[8];
            int lo=D.inj_lo;
            auto step=[&](){
                D.inj_hi=pos;D.inj_lo=lo;D.pend=k;
                if(D.draft(1200,pos+k,k,guess)!=k)throw std::runtime_error("bad draft");
            };
            flow_d=0;
            for(int i=0;i<5;i++)step();
            std::copy(guess,guess+k,ref);auto q=D.lastq;
            std::vector<float> scores,gate(D.hgate,D.hgate+k*D2R);
            std::vector<int> ids;
            for(int c=0;c<3;c++){
                scores.insert(scores.end(),D.htv[c],D.htv[c]+k*16);
                ids.insert(ids.end(),D.hti[c],D.hti[c]+k*16);
            }
            std::vector<int> opts;
            for(int i=0;i<40;i++)opts.push_back(i);
            flow_prof=true;step();flow_prof=false;
            for(int rep=0;rep<8;rep++)for(int j=0;j<int(opts.size());j++){
                flow_d=opts[(rep*5+(rep%2?opts.size()-1-j:j))%opts.size()];
                flow_prof=((flow_d==0||flow_d==7) && rep%2==0);
                step();
                flow_prof=false;
                double st=now_s(); for(int a=0;a<5;a++)step();double us=(now_s()-st)*2e5;
                bool ok=std::equal(guess,guess+k,ref)&&q==D.lastq&&!memcmp(gate.data(),D.hgate,k*D2R*4);
                for(int c=0;c<3;c++)ok=ok&&!memcmp(scores.data()+k*16*c,D.htv[c],k*64)&&!memcmp(ids.data()+k*16*c,D.hti[c],k*64);
                printf("draft_res %d %d %d %d %d %.3f\n",pos,R,rep,flow_d,int(ok),us);fflush(stdout);
            }
        };
        for(int n:{336,600,792,3066})for(int r:{4,8})profile(r,n);
        return 0;
    }

    if(env("MG_MATRIX_CHECK")){
        // Exercise both sides of the ring boundary. Re-use the same
        // synthetic prefix for all paths. All reads happen after D.draft sync.
        for(int n:{512}) {
            D.rewound(0);
            for(int start=0;start<n;start+=256)D.after_chunk(start,std::min(256,n-start),n);
            int lo=D.inj_lo;
            for(int R:{4,8}){
                D.R=R;
                int k=R-1;
                std::vector<float> hidden(R*N),got(R*N);
                int guess[8]={},ref[8]={};
                std::vector<float> confid;
                auto run=[&](){
                    D.inj_hi=n;D.inj_lo=lo;D.pend=k;
                    if(D.draft(1200,n+k,k,guess)!=k)throw std::runtime_error("draft size");
                };
                D.kv_mode=0;D.draft_route=D.draft_route4=1;
                run();std::copy(guess,guess+k,ref);confid=D.lastq;
                CK(cudaSetDevice(0));CK(cudaMemcpy(hidden.data(),D.D[0].xn,hidden.size()*4,cudaMemcpyDeviceToHost));

                for(int kind=0;kind<4;kind++){
                    std::vector<int> opt={-21,0,-1,-9,-14,-20,30000,31000,32000,33000,34000,35000,36000,37000,38000,39000};
                    if(kind==2||kind==3){
                        for(int v:{30100,33200,34200,35300,34600,32600})
                            opt.push_back(v);
                    }
                    for(int rep=0;rep<5;rep++)for(int j=0;j<int(opt.size());j++){
                        int i=(j*7+rep*3)%int(opt.size());
                        D.draft_tiles[R][kind]=opt[i];
                        run();double start=now_s();
                        for(int a=0;a<6;a++)run();
                        const double us=(now_s()-start)*1e6/6;
                        bool ok=std::equal(guess,guess+k,ref)&&confid==D.lastq;
                        for(int c=0;c<VR;c++){
                            CK(cudaSetDevice(c));
                            CK(cudaMemcpy(got.data(),D.D[c].xn,got.size()*4,cudaMemcpyDeviceToHost));
                            ok=ok&&!memcmp(got.data(),hidden.data(),got.size()*4)&&std::all_of(got.begin(),got.end(),[](float v){return std::isfinite(v);});
                        }
                        printf("tile_%s %d %d %d %d %.3f\n",ok?"pass":"fail",R,kind,rep,opt[i],us);fflush(stdout);
                    }
                    D.draft_tiles[R][kind]=-21;
                }
            }
        }
        return 0;
    }
    if(env("MG_ROUTE_CHECK")){
        // Exercise both sides of the ring boundary. Re-use the same
        // synthetic prefix for all paths. All reads happen after D.draft sync.
        for(int n:{256,3066,3072}) {
            D.rewound(0);
            for(int start=0;start<n;start+=256)D.after_chunk(start,std::min(256,n-start),n);
            int lo=D.inj_lo;
            for(int R:{4,8}){
                D.R=R;
                int k=R-1;
                std::vector<float> hidden(R*N),got(R*N);
                int guess[8]={},ref[8]={};
                std::vector<float> confid;
                auto run=[&](){
                    D.inj_hi=n;D.inj_lo=lo;D.pend=k;
                    if(D.draft(1200,n+k,k,guess)!=k)throw std::runtime_error("draft size");
                };
                D.kv_mode=D.draft_route=D.draft_route4=0;
                run();std::copy(guess,guess+k,ref);confid=D.lastq;
                CK(cudaSetDevice(0));CK(cudaMemcpy(hidden.data(),D.D[0].xn,hidden.size()*4,cudaMemcpyDeviceToHost));
                std::vector<int> routes={0,1,11,0,0,0,1,11};
                std::vector<int> caches={0,0,0,1,2,3,3,3};
                for(int rep=0;rep<8;rep++)for(int j=0;j<8;j++){
                    int i=(j*5+rep*3)%8;
                    D.kv_mode=caches[i];D.draft_route=D.draft_route4=routes[i];
                    run();double start=now_s();
                    for(int a=0;a<10;a++)run();
                    const double us=(now_s()-start)*1e5;
                    if(!std::equal(guess,guess+k,ref)||confid!=D.lastq)return 20;
                    for(int c=0;c<VR;c++){
                        CK(cudaSetDevice(c));
                        CK(cudaMemcpy(got.data(),D.D[c].xn,got.size()*4,cudaMemcpyDeviceToHost));
                        if(memcmp(got.data(),hidden.data(),got.size()*4)||!std::all_of(got.begin(),got.end(),[](float v){return std::isfinite(v);}))return 21;
                    }
                    printf("d_pass %d %d %d %d %d %.3f\n",n,R,rep,routes[i],caches[i],us);
                    fflush(stdout);
                }
            }
        }
        return 0;
    }
    for(int n:{256,1024}){
        D.rewound(0);
        for(int start=0;start<n;start+=256)D.after_chunk(start,256,n);
        for(int R:{4,8}){
            D.R=R;
            std::vector<float> hidden(R*N),got(R*N);
            int guess[8]={},ref[8]={};
            std::vector<float> confid;
            auto run=[&](int opt){
                D.fast4=D.fast8=opt;
                D.inj_hi=n;D.inj_lo=0;D.pend=R-1;
                if(D.draft(1200,n+R-1,R-1,guess)!=R-1)throw std::runtime_error("draft size");
            };
            run(0);std::copy(guess,guess+R-1,ref);confid=D.lastq;
            CK(cudaSetDevice(0));CK(cudaMemcpy(hidden.data(),D.D[0].xn,hidden.size()*4,cudaMemcpyDeviceToHost));
            double us[21][5]={};
            for(int rep=0;rep<5;rep++)for(int it=0;it<21;it++){
                int i=(it*11+rep*4)%21;
                run(-i);double start=now_s();
                for(int j=0;j<6;j++)run(-i);
                us[i][rep]=(now_s()-start)*1e6/6;
                if(!std::equal(guess,guess+R-1,ref)||confid!=D.lastq)return 20;
                for(int c=0;c<VR;c++){
                    CK(cudaSetDevice(c));
                    CK(cudaMemcpy(got.data(),D.D[c].xn,got.size()*4,cudaMemcpyDeviceToHost));
                    if(memcmp(got.data(),hidden.data(),got.size()*4)||!std::all_of(got.begin(),got.end(),[](float v){return std::isfinite(v);}))return 21;
                }
            }
            printf("draft context=%d t=%d",n,R);
            for(int i=0;i<21;i++){std::sort(us[i],us[i]+5);printf(" p%d=%.3f",-i,us[i][2]);}
            puts("");fflush(stdout);
        }
    }
    return 0;
}
