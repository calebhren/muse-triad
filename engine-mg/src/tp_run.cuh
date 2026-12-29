    // Verification route 0 is TP3D direct exchange. Other modes split
    // ownership across the two PIX peers. The drafter retains its own joins.
    int route[WMAX+1]={};
    int sw_reduce[WMAX+1]={};
    void tp_sum(Card& K,int T,const float* pw,const float* wn) {
        unsigned k=K.tk++;
#define TP_ARGS K.part,size_t(T)*N,K.peers[0],K.peers[1],Xch{},k,K.c,K.x,pw,wn,K.lx

        // A mode is fixed for all ranks for the duration of an exchange.
        // 1=reduced barriers, 2=also stage local loads, 3=also prefer PHB.
        // Modes 4..6 flip the topology for the equivalent local variants.
        const int fm=mg::flow_sync;
        if(fm>=7 && fm<=10){
            switch(fm){
            case 7:tp_flowjoin<2,SG_O,true,true,4><<<T,1024,0,K.st>>>(TP_ARGS);break;
            case 8:tp_flowjoin<2,SG_O,true,true,5><<<T,1024,0,K.st>>>(TP_ARGS);break;
            case 9:tp_flowbridge<2,SG_O,10,4><<<T,1024,0,K.st>>>(TP_ARGS);break;
            case 10:tp_flowbridge<2,SG_O,10,5><<<T,1024,0,K.st>>>(TP_ARGS);break;
            }
            return;
        }
        if(fm>=1 && fm<=6 && (route[T]==0 || route[T]==1)){
            const bool relay=(route[T]==1) != (fm>3);
#define FLOW_LAUNCH(M) do { if(relay) tp_flowbridge<2,SG_O,10,M><<<T,1024,0,K.st>>>(TP_ARGS); else tp_flowjoin<2,SG_O,true,true,M><<<T,1024,0,K.st>>>(TP_ARGS); }while(0)
            switch((fm-1)%3){
            case 0: FLOW_LAUNCH(1);break;
            case 1: FLOW_LAUNCH(2);break;
            default: FLOW_LAUNCH(3);break;
            }
#undef FLOW_LAUNCH
            return;
        }
        const int opt=T<=4 ? sw_reduce[T]&5 : 0;
        if(opt && route[T]==0){
            if(opt==1)tp_swjoin<2,SG_O,true,false><<<T,1024,0,K.st>>>(TP_ARGS);
            else if(opt==4)tp_swjoin<2,SG_O,false,true><<<T,1024,0,K.st>>>(TP_ARGS);
            else tp_swjoin<2,SG_O,true,true><<<T,1024,0,K.st>>>(TP_ARGS);
            return;
        }
        if(opt && route[T]==1){
            if(opt==1)tp_bridge<2,SG_O,10><<<T,1024,0,K.st>>>(TP_ARGS);
            else if(opt==4)tp_swbridge<2,SG_O,1><<<T,1024,0,K.st>>>(TP_ARGS);
            else tp_swbridge<2,SG_O,10><<<T,1024,0,K.st>>>(TP_ARGS);
            return;
        }
        switch(route[T]){
          case 1: tp_bridge<2,SG_O,1><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 2: tp_bridge<2,SG_O,2><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 3: tp_bridge<2,SG_O,3><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 4: tp_bridge<2,SG_O,4><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 5: tp_bridge<2,SG_O,5><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 6: tp_bridge<2,SG_O,6><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 7: tp_bridge<2,SG_O,7><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 8: tp_bridge<2,SG_O,8><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 9: tp_bridge<2,SG_O,9><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 10: tp_bridge<2,SG_O,10><<<T,1024,0,K.st>>>(TP_ARGS);break;
          case 11: tp_bridge<2,SG_O,11><<<T,1024,0,K.st>>>(TP_ARGS);break;
          default:tp_join<2,SG_O><<<T,1024,0,K.st>>>(TP_ARGS);
        }
#undef TP_ARGS
    }
    std::atomic<unsigned> posted[TP_RANKS][2]{};
    std::atomic<unsigned> pf_sent[TP_RANKS][2]{};
    // Reduce each third on one rank, then distribute its FP32 sum.
    // The two phases move four row sets across PCIe per reduction.
    void tp_reduce(Card& K,int s,int at,int n,const Mat& W,const __half* X,const float* pw,const float* wn,bool last=false) {
        const int c=K.c;
        const unsigned k=K.hj[s]++, slot=k%XSLOTS;
        const size_t row=size_t(at)*N,off=size_t(slot)*M.tmax*N+row;
        auto st=K.hs[s],cp=K.hc[s];
        gemm_q4k(W.d,W.rows,W.nb,X,n,K.part+row,N,st);
        CK(cudaEventRecord(K.hp[s],st));
        CK(cudaStreamWaitEvent(cp,K.hp[s],0));
        const bool partitioned=n>=128;
        if(partitioned) {
            static_assert(XSLOTS>=2 && TP_RANKS==3);
            const int bounds[4]={0,n/3,(2*n)/3,n};
            for(int i=1;i<=2;i++) {
                const int p=(c+i)%3;
                const int cnt=bounds[p+1]-bounds[p];
                if(!cnt)continue;
                auto& O=M.cards[p];
                float* dst=lane_for(p,c) ? O.dinbox2 : O.dinbox;
                const size_t a=size_t(bounds[p])*N;
                CK(cudaMemcpyPeerAsync(dst+off+a,p,K.part+row+a,c,size_t(cnt)*N*4,cp));
            }
            // evx[s] otherwise belongs to the inactive dual-card path. Reuse
            // is safe because each rank must queue all three scatter waits
            // before publishing its gather, and no rank can start k+1 until
            // all three gathers have been published. Keep hx[s] double buffered.
            CK(cudaEventRecord(K.evx[s],cp));
            pf_sent[c][s].store(k+1,std::memory_order_release);
            for(int p=0;p<3;p++) if(c!=p) {
                while(pf_sent[p][s].load(std::memory_order_acquire)<k+1) std::this_thread::yield();
                CK(cudaStreamWaitEvent(cp,M.cards[p].evx[s],0));
            }
            const int count=(bounds[c+1]-bounds[c])*N;
            const size_t a=size_t(bounds[c])*N;
            if(count) {
                tp_pf_add<<<cdiv(count,256),256,0,cp>>>(K.part+row+a,K.dinbox+off+a,K.dinbox2+off+a,c,count);
                for(int i=1;i<=2;i++){
                    const int p=(c+i)%3;
                    CK(cudaMemcpyPeerAsync(M.cards[p].dinbox+off+a,p,K.dinbox+off+a,c,size_t(count)*4,cp));
                }
            }
        } else {
            for(int i=1;i<=2;i++){
                int p=(c+i)%3;
                Card& O=M.cards[p];
                float* dst=lane_for(p,c) ? O.dinbox2 : O.dinbox;
                CK(cudaMemcpyPeerAsync(dst+off,p,K.part+row,c,size_t(n)*N*4,cp));
            }
        }
        CK(cudaEventRecord(K.hx[s][slot],cp));
        CK(cudaStreamWaitEvent(st,K.hx[s][slot],0));
        // Re-record k+2 only after every peer has posted k+1 and thus waited on k.
        posted[c][s].store(k+1,std::memory_order_release);
        for(int p=0;p<3;p++) if(c!=p) {
            while(posted[p][s].load(std::memory_order_acquire)<k+1) std::this_thread::yield();
            CK(cudaStreamWaitEvent(st,M.cards[p].hx[s][slot],0));
        }
        if(partitioned) tp_dma<true><<<n,1024,0,st>>>(nullptr,K.dinbox+off,nullptr,c,K.x+row,pw,wn,last?K.xa+row:nullptr,last?nullptr:K.xa16+row);
        else tp_dma<false><<<n,1024,0,st>>>(K.part+row,K.dinbox+off,K.dinbox2+off,c,K.x+row,pw,wn,last?K.xa+row:nullptr,last?nullptr:K.xa16+row);
    }
    void tp_prefill(int c,int pos0,int T,int need) {
        CK(cudaSetDevice(c));
        Card& K=M.cards[c];
        const int streams=halves && T>=512 ? 2 : 1;
        const int h=streams==1 ? T : cdiv(T,256)*128, at[]={0,h}, cnt[]={h,T-h};
        const float scale=1.f/sqrtf(float(HD));
        CK(cudaMemcpyAsync(K.xa,hemb,size_t(T)*N*4,cudaMemcpyHostToDevice,K.st));
        k_rms_t<<<T,1024,0,K.st>>>(K.xa,nullptr,K.x,nullptr,N,EPS);
        k_rms_t<<<T,1024,0,K.st>>>(K.x,K.L[0].an,nullptr,K.xa16,N,EPS);
        if(streams==2){
            CK(cudaEventRecord(K.hk[1],K.st));
            CK(cudaStreamWaitEvent(K.hs[1],K.hk[1],0));
        }
        for(int il=0;il<int(K.L.size());il++){
            Layer& L=K.L[il];
            const bool last=il+1==int(K.L.size());
            const bool kvonly=last && need>=T && K.L.size()==NL;
            const int win=L.swa ? M.swa_window : 0;
            for(int s=0;s<streams;s++){
                const int t=at[s],n=cnt[s],stride=L.qkvg.rows;
                const size_t row=size_t(t)*N;
                auto st=K.hs[s];
                // Constant offset between streams despite per-layer KV counts.
                float* q=K.qkvg+size_t(t)*QKVG;
                __half* o=K.o16+size_t(t)*QC;
                for(int k=0;k<5;k++) if(FEAT_L[k]==il){
                    if(K.rfeat) k_d2_feat<<<cdiv(n*N,256),256,0,st>>>(K.x+row,n,k,nullptr,K.rfeat+row*5);
                    if(hfeat && c==0) CK(cudaMemcpyAsync(hfeat+size_t(k)*T*N+row,K.x+row,size_t(n)*N*4,cudaMemcpyDeviceToHost,st));
                }
                gemm_q4k(L.qkvg.d,stride,L.qkvg.nb,K.xa16+row,n,q,stride,st);
                tp_qk<<<dim3(L.qh+L.nk,n),HD,0,st>>>(q,stride,L.qn,L.kn,pos0+t,L.swa,M.rope_base,L.K,L.V,L.cap,0,L.qh,L.nk);
                if(kvonly) continue;
                if(streams==2){
                    if(!s) CK(cudaEventRecord(K.hk[0],st));
                    else CK(cudaStreamWaitEvent(st,K.hk[0],0));
                }
                k_fa2<0,0,16><<<dim3(cdiv(n,16),L.qh/4),FT,0,st>>>(q,stride,n,L.K,L.V,L.cap,pos0+t,win,scale,o,L.qh*HD,(L.qh+2*L.nk)*HD,L.split);
                tp_reduce(K,s,t,n,L.o,o,L.pa,L.fn);
            }
            if(kvonly) break;
            for(int s=0;s<streams;s++){
                int t=at[s],n=cnt[s];
                size_t row=size_t(t)*N;
                auto st=K.hs[s];
                float* gu=K.gu+2*row;
                __half* h16=K.h16+row;
                gemm_q4k(L.gu.d,L.gu.rows,L.gu.nb,K.xa16+row,n,gu,2*N,st);
                tp_silu<<<cdiv(n*N,256),256,0,st>>>(gu,h16,n);
                tp_reduce(K,s,t,n,L.fd,h16,L.pf,last?K.onorm:K.L[il+1].an,last);
            }
        }
        if(streams==2){
            CK(cudaEventRecord(K.hk[1],K.hs[1]));
            CK(cudaStreamWaitEvent(K.st,K.hk[1],0));
        }
        if(need<T && K.out.d) head(K,T-1,false);
        CK(cudaStreamSynchronize(K.st));
    }
