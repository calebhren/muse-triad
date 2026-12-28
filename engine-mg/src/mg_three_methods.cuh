    // Device 0 enqueues both its own and the helper's work. Device 1
    // consumes the published event only after cudaEventRecord has returned.
    // A GPU join cannot prevent host submission from running ahead. Before
    // recording a reused event, require device 1's host to have submitted
    // its previous wait. Each prefill half has a separate event ring.
    void gate(Card& K,int il,int n,int t0,int s,bool decode) {
        auto& A=*M.third;
        auto& D=A.card;
        int c=K.c;
        unsigned q=++A.seq[c][s];
        auto st=K.hs[s], ds=D.hs[s];
        auto done=A.done[s][q%2];
        const auto& G=K.L[il].gu;
        const auto& H=D.L[il].gu;
        size_t row=size_t(t0)*N, off=size_t(t0)*2*LOCAL;
        if(!c) CK(cudaEventRecord(A.ready[s],st));
        if(decode) {
            LrX p=c?K.lx:packed(A.src,n);
            lr_T(K,GU,G,p,n,K.gu,2*LOCAL);
        } else {
            gemm_q4k(G.d,G.rows,G.nb,K.xa16+row,n,K.gu+off,2*LOCAL,st);
            k_local16<<<cdiv(n*LOCAL,256),256,0,st>>>(K.gu+off,K.h16+size_t(t0)*FFC,n);
        }
        if(!c) {
            CK(cudaSetDevice(2));
            CK(cudaStreamWaitEvent(ds,A.ready[s],0));
            if(decode) {
                CK(cudaMemcpyPeerAsync(A.dst,2,A.src,0,PACK*n,ds));
                lr_T(D,GU,H,packed(A.dst,n),n,D.gu,2*LOCAL);
                k_tail<true><<<cdiv(n*LOCAL/2,256),256,0,ds>>>(D.gu,n,A.tail[0],A.tail[1],nullptr,nullptr);
            } else {
                CK(cudaMemcpyPeerAsync(D.xa16+row,2,M.cards[0].xa16+row,0,size_t(n)*N*2,ds));
                gemm_q4k(H.d,H.rows,H.nb,D.xa16+row,n,D.gu+off,2*LOCAL,ds);
                size_t h=size_t(t0)*FFC;
                k_tail<false><<<cdiv(n*LOCAL/2,256),256,0,ds>>>(D.gu+off,n,nullptr,nullptr,
                    M.cards[0].h16+h,M.cards[1].h16+h);
            }
            if (q>2)
                while (A.consumed[s].load(std::memory_order_acquire)<q-2)
                    std::this_thread::yield();
            CK(cudaEventRecord(done,ds));
            A.posted[s].store(q,std::memory_order_release);
            CK(cudaSetDevice(0));
        } else {
            while(A.posted[s].load(std::memory_order_acquire)<q) std::this_thread::yield();
        }
        // Stress option for the layer test deliberately delays the waiter.
        if (c && !K.out.d && env("MG_TEST_LAG")) std::this_thread::sleep_for(std::chrono::microseconds(120));
        CK(cudaStreamWaitEvent(st,done,0));
        if(c) A.consumed[s].store(q,std::memory_order_release);
        if(decode)
            k_lrprep<2,NBD,SG_GU><<<n,1024,0,st>>>(K.gu,2*LOCAL,NBD,K.lx,size_t(n)*2*LOCAL,A.tail[c]);
    }
    void read_gu(Card& K,int il,int n,int t0=0,int s=0) {
        if(M.third) {gate(K,il,n,t0,s,false);return;}
        auto& G=K.L[il].gu;
        auto gu=K.gu+size_t(t0)*2*FFC;
        gemm_q4k(G.d,G.rows,G.nb,K.xa16+size_t(t0)*N,n,gu,2*FFC,K.hs[s]);
        k_swiglu16<<<cdiv(n*FFC,256),256,0,K.hs[s]>>>(gu,K.h16+size_t(t0)*FFC,n);
    }
    void write_ffn(Card& K,int il,int n) {
        auto& L=K.L[il];
        if(M.third) {
            gate(K,il,n,0,0,true);
            lr_T(K,WD,L.fd,K.lx,n,K.part,N);
        } else {
            lr_T(K,GU,L.gu,K.lx,n,K.gu,2*FFC);
            lr<1>(K,WD,L.fd,K.gu,2*FFC,n,K.part,N);
        }
    }

