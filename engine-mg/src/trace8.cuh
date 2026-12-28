    // Timed events belong to the rank whose stream records them. There are
    // no additional host waits, inter-rank waits or barriers inside a window.
    static constexpr int NS=10, NE=NS*NL+3;
    struct EventList {
        std::vector<cudaEvent_t> marks;
        void init(){
            if(!marks.empty())return;
            marks.resize(NE);
            for(auto &v:marks)CK(cudaEventCreate(&v));
        }
        double us(int i,int j){
            float ms;
            CK(cudaEventElapsedTime(&ms,marks[i],marks[j]));
            return ms*1e3;
        }
    };
    EventList events8[3];
    bool instrument=false;
    int probes=0;
    int trace_limit=env("MG_TRACE8")?std::atoi(env("MG_TRACE8")):0;
    int current8=0;
    void report8(int id,int pos,double dt){
        for(int c=0;c<3;c++){
            CK(cudaSetDevice(c));
            auto& E=events8[c];
            fprintf(stderr,"trace8 %d %d %d %d %.3f %.3f %.3f %.3f %.3f\n",id,pos,current8,c,dt,E.us(0,NE-1),E.us(NS*NL,NE-2),E.us(NE-2,NE-1),E.us(0,NS*NL));
            for(int i=0;i<NL;i++){
                auto& L=M.cards[c].L[i];
                fprintf(stderr,"part8 %d %d %d %d %d %d %d %d",id,pos,current8,c,i,int(L.swa),L.qh,L.nk);
                for(int j=0;j<NS;j++)fprintf(stderr," %.3f",E.us(i*NS+j,i*NS+j+1));
                fprintf(stderr,"\n");
            }
        }
    }
    // Code, query warp groups (104 / 112 / 80 groups), output, GU, down,
    // exchange routing, activation preparation, vocabulary head.
    struct Scheme { int impl,q104,q112,q80,o,gu,d,route,act,head,att,combine; };
    Scheme cfg8={};
    void config8(Scheme a){
        if(a.impl<0||a.impl>14||a.route<0||a.route>11||a.att<0||a.att>11||a.combine<0||a.combine>1||a.act<0||a.act>1||a.head<0||a.head>5)
            throw std::runtime_error("invalid wide profile");
        const int mx=a.impl<=6?8:a.impl<=9?10:16;
        for(int v:{a.q104,a.q112,a.q80,a.o,a.gu,a.d})if(v<1||v>mx)
            throw std::runtime_error("invalid block size");
        cfg8=a;
        route[8]=a.route;
        fopt[1][8]=a.act;
        static constexpr LrCfg h[]={{2,8,8},{1,8,8},{1,4,8},{2,4,4},{1,4,4},{1,2,4}};
        lcfg[HEAD][8]=h[a.head];
    }
    static Scheme parse8(const char* text){
        Scheme a={};
        if(std::sscanf(text,"%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",&a.impl,&a.q104,&a.q112,&a.q80,&a.o,&a.gu,&a.d,&a.route,&a.act,&a.head,&a.att,&a.combine)<10)
            throw std::runtime_error("invalid MG_EIGHT");
        return a;
    }
    void flex8(Card& K,Kind kd,const Mat& m,float* y){
        const auto& a=K.lx;
        const auto& f=cfg8;
        const int b=kd==QKV?(m.rows==3328?f.q104:m.rows==3584?f.q112:f.q80):kd==WO?f.o:kd==GU?f.gu:f.d;
        const int order=kd==GU||kd==WD;
        if(m.rows%64||m.nb>26||cdiv(m.nb,seg[kd])>7||(seg[kd]!=4&&seg[kd]!=6))
            throw std::runtime_error("invalid projection dimensions");
#define FLEX(V,R,MX,U,P) case V:k_flex8<8,R,MX,U,P><<<dim3(cdiv(m.rows,32*R*b),seg[kd]),32*b,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,y,m.rows,order,m.nb,seg[kd]);break;
        switch(f.impl){
            FLEX(1,2,8,4,false) FLEX(2,2,8,2,false) FLEX(3,2,8,1,false)
            FLEX(4,2,8,4,true) FLEX(5,2,8,2,true) FLEX(6,2,8,1,true)
            FLEX(7,2,10,4,false) FLEX(8,2,10,2,false) FLEX(9,2,10,1,false)
            FLEX(10,1,16,4,false) FLEX(11,1,16,2,false) FLEX(12,1,16,1,false)
            FLEX(13,1,16,4,true) FLEX(14,1,16,1,true)
            default:throw std::runtime_error("invalid flex kernel");
        }
#undef FLEX
    }
    // CLI diagnostic only. At short positions every KV write is confined to
    // this same uncommitted window, so every variant sees the same prefix.
    void replay8(const int* ids,int pos,const char* file){
        if(pos+8>=M.swa_window || M.cards[0].L.size()!=NL)throw std::runtime_error("invalid replay context");
        FILE *fp=std::fopen(file,"r");if(!fp)throw std::runtime_error("missing replay list");
        std::vector<Scheme> list;
        char line[192];
        while(fgets(line,sizeof line,fp)) list.push_back(parse8(line));
        fclose(fp);
        if(list.empty()||list[0].impl!=0||list.size()>350)throw std::runtime_error("bad sweep");
        const int reps=env("MG_REPS8")?atoi(env("MG_REPS8")):5;
        if(reps<1||reps>30)throw std::runtime_error("bad repeat count");
        int out[8],refid[8];
        const int save=trace_limit;trace_limit=0;
        config8(list[0]);for(int i=0;i<5;i++)runw(ids,8,pos,refid);
        std::vector<float> ref[3],tmp;
        auto fetch=[&](int c,std::vector<float>& a){
            CK(cudaSetDevice(c));a.resize(size_t(8)*vrows(c));
            CK(cudaMemcpy(a.data(),M.cards[c].logits,a.size()*sizeof(float),cudaMemcpyDeviceToHost));
        };
        for(int c=0;c<3;c++){
            fetch(c,ref[c]);
            for(float z:ref[c])if(!std::isfinite(z))throw std::runtime_error("invalid reference");
        }
        const int count=int(list.size());
        for(int r=0;r<reps;r++)for(int i=0;i<count;i++){
            int j=((r%2?count-1-i:i)+13*(r/2))%count;
            config8(list[j]);current8=j;
            const bool trace=r==0 && env("MG_DETAIL8") && j<atoi(env("MG_DETAIL8"));
            if(trace){instrument=true;runw(ids,8,pos,out);instrument=false;report8(-1,pos,0);}
            const double t0=now_s();
            runw(ids,8,pos,out);
            const double us=1e6*(now_s()-t0);
            if(memcmp(out,refid,sizeof out))throw std::runtime_error("token mismatch");
            if(r==0||r+1==reps)for(int c=0;c<3;c++){
                fetch(c,tmp);
                if(memcmp(tmp.data(),ref[c].data(),tmp.size()*sizeof(float)))throw std::runtime_error("score mismatch");
            }
            fprintf(stderr,"test8 %d %d %d %.3f\n",pos,r,j,us);
        }
        config8(list[0]);current8=0;trace_limit=save;
    }
