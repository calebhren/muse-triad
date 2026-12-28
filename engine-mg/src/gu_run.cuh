    int guopt[9]={};
    template<int T> void gu_launch(Card& K,Layer& L,int p){
        auto &m=L.gu;
        const auto& a=K.lx;
        const int v=p/1000,s=(p/100)%10,b=p%100;
        if(m.nb!=26 || m.rows!=2*N || p<0 || b<2 || s>3)throw std::runtime_error("bad gate shape");
#define GU_L(C,R,M,U,P) case C:{if(b>M)throw std::runtime_error("bad gate block");int blocks=cdiv(m.rows,32*R*b);k_gup<T,R,M,U,P><<<s==1?dim3(blocks*4):dim3(blocks,4),32*b,0,K.st>>>((const uint4*)m.d,a.xh,a.ssn,a.un,K.gu,s);return;}
        switch(v){
            GU_L(1,1,16,4,0) GU_L(2,1,16,4,2) GU_L(3,1,16,2,2) GU_L(4,1,16,1,0)
            GU_L(5,2,8,4,0) GU_L(6,2,8,4,2) GU_L(7,2,8,2,2) GU_L(8,2,8,1,0)
            GU_L(9,1,16,2,0) GU_L(10,2,8,4,1) GU_L(11,2,8,2,0)
            GU_L(12,2,10,4,2) GU_L(13,2,8,1,2)
            default:throw std::runtime_error("unknown gate profile");
        }
#undef GU_L
    }
    void gate(Card& K,Layer& L,int T){
        int p=guopt[T];
        if(!p||p>=30000){project_w(K,GU,L.gu,T,K.gu,L.swa);return;}
#define GT(T) case T:gu_launch<T>(K,L,p);return;
        switch(T){GT(1) GT(2) GT(3) GT(4) GT(5) GT(6) GT(7) GT(8)}
#undef GT
    }
    void replay_gu(const int *ids,int pos,const char *file){
        if(pos+8>=M.swa_window||M.cards[0].L.size()!=NL)throw std::runtime_error("bad GU replay");
        FILE* fp=fopen(file,"r");if(!fp)throw std::runtime_error("no GU sweep");
        std::vector<int> opt[9];int w,p;
        while(fscanf(fp,"%d%d",&w,&p)==2){
            if(w<1||w>8||p<0||opt[w].size()>=32)throw std::runtime_error("bad GU sweep");
            opt[w].push_back(p);
        }
        fclose(fp);
        const int nr=env("MG_GU_N")?atoi(env("MG_GU_N")):5;
        if(nr<1||nr>20)throw std::runtime_error("bad repeats");
        int id[8],ref[8];
        for(int T:{8,4,6,2,7,3,5,1}){
            int saved=guopt[T],count=opt[T].size();
            if(!count)continue;
            guopt[T]=0;
            for(int j=0;j<3;j++)runw(ids,T,pos,ref);
            std::vector<float> base[3],tmp;
            auto read=[&](int c,std::vector<float>& x){
                CK(cudaSetDevice(c));x.resize(size_t(T)*vrows(c));
                CK(cudaMemcpy(x.data(),M.cards[c].logits,x.size()*4,cudaMemcpyDeviceToHost));
            };
            for(int c=0;c<3;c++){
                read(c,base[c]);for(auto x:base[c])if(!std::isfinite(x))throw std::runtime_error("invalid GU control");
            }
            for(int r=0;r<nr;r++)for(int i=0;i<count;i++){
                int j=((r%2?count-1-i:i)+3*(r/2))%count;
                guopt[T]=opt[T][j];
                double start=now_s(); runw(ids,T,pos,id);
                double us=(now_s()-start)*1e6;
                if(memcmp(id,ref,T*sizeof(int)))throw std::runtime_error("GU token mismatch");
                if(!r||r==nr-1)for(int c=0;c<3;c++){
                    read(c,tmp);
                    if(memcmp(base[c].data(),tmp.data(),tmp.size()*4))throw std::runtime_error("GU score mismatch");
                }
                fprintf(stderr,"gupass %d %d %d %d %.3f\n",pos,T,r,guopt[T],us);
            }
            guopt[T]=saved;
        }
    }

