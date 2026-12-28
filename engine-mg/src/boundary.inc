    // Private process-local text checkpoints. Normal rewind and its snapshot
    // eviction decisions have already run. Never short-circuit final chunks.
    struct Boundary {
        Conv data;
        int start=0, total=0, owner=0;
        std::vector<unsigned char> origin[3], feat[3];
        long age=0;
    } store[2];
    int mode=optflow("MG_BOUNDARY"), planned=0, skip_to=0, orig=0, full_len=0;
    long tick=0;
    bool had_image=false;
    static constexpr size_t feature_bytes=size_t(1024)*D2FC*sizeof(__half);
    void initial_state(Boundary& b,int p) {
        if(!p)return;
        all3([&](int c){
            CK(cudaSetDevice(c));
            Card& K=M.cards[c];
            auto& buf=b.origin[c];
            size_t need=0;
            for(auto& l:K.L) need+=size_t(l.nk)*p*HD*4;
            buf.resize(need);
            const size_t bytes=size_t(p)*HD*2;
            size_t off=0;
            for(auto& l:K.L) for(int j=0;j<l.nk;++j){
                const size_t at=size_t(j)*l.cap*HD;
                CK(cudaMemcpyAsync(buf.data()+off,l.K+at,bytes,cudaMemcpyDeviceToHost,K.st));off+=bytes;
                CK(cudaMemcpyAsync(buf.data()+off,l.V+at,bytes,cudaMemcpyDeviceToHost,K.st));off+=bytes;
            }
            CK(cudaStreamSynchronize(K.st));
        });
    }
    void restore_frame(Boundary& b,bool test){
        auto& data=b.data;
        auto& ss=data.snaps.at(0);
        if(test){pk.pool.mismatch.store(false);pk.pool.tested.store(0);pk.pool.roundtrip=true;}
        pk.global_kv(data,data.nprompt,false);
        pk.restore(ss);
        pk.pool.roundtrip=false;
        if(test){
            if(pk.pool.mismatch.load()||!pk.pool.tested.load())throw std::runtime_error("cache byte mismatch");
            std::fprintf(stderr,"BND checked %zu bytes\n",pk.pool.tested.load());
        }
        toks=data.toks;
        hi=ss.hi;
        dr->rewound(data.nprompt);
        if(hi!=data.nprompt || dr->inj_hi!=ss.d_hi || dr->inj_lo!=ss.d_lo ||
           dr->top!=ss.d_top || dr->pend)throw std::runtime_error("checkpoint state");
    }
    void replay(Boundary& b,int end){
        const int pos=b.data.nprompt;
        // A full chunk's target output does not depend on future tokens.
        // The drafter injects only rows [end-3056, end). Re-run precisely
        // those original partial chunks on each rank with the new end.
        dr->rewound(0);
        for(int j=0;j<3;++j){
            const int base=pos-(3-j)*1024;
            if(base+1024<=end-D2RING+2*WMAX)continue;
            all3([&](int c){
                CK(cudaSetDevice(c));Card& K=M.cards[c];
                CK(cudaMemcpyAsync(K.rfeat,b.feat[0].data()+size_t(j)*feature_bytes,feature_bytes,cudaMemcpyHostToDevice,K.st));
                CK(cudaStreamSynchronize(K.st));
            });
            dr->after_chunk(base,1024,end);
        }
        if(dr->inj_lo!=end-D2RING+2*WMAX || dr->inj_hi!=pos || dr->top!=pos || dr->pend)
            throw std::runtime_error("checkpoint draft rows");
    }
    // Stored cap also budgets scratch and simultaneous retained-prefix comparison.
    static constexpr size_t compact_limit=size_t(800)<<20;
    static constexpr size_t slice=size_t(4)<<20;
    size_t compact_estimate(int pos,int p) {
        size_t need=3*feature_bytes+slice+size_t(pos)*sizeof(int);
        auto rounded=[](size_t n){return ((n+HostPool::BLK-1)/HostPool::BLK)*HostPool::BLK;};
        for(int c=0;c<3;++c){
            size_t g=0,r=0;
            for(auto& l:M.cards[c].L){
                const size_t row=size_t(l.nk)*HD*4;
                if(l.swa)r+=row*std::min(pos,l.cap);
                else g+=row*pos;
                need+=2*row*p;
            }
            r+=size_t(D2L)*std::min(D2RING,pos+WMAX)*dr->D[c].nk*HD*4;
            need+=rounded(g)+rounded(r);
        }
        return need;
    }
    bool compact_save(Boundary& b, int i){
        auto* dest=b.feat[0].data()+size_t(i)*feature_bytes;
        std::vector<unsigned char> tmp;try {tmp.resize(slice);} catch(const std::bad_alloc&){return false;}
        for(int c=0;c<3;c++){
            Card& K=M.cards[c];CK(cudaSetDevice(c));
            const auto* src=reinterpret_cast<const unsigned char*>(K.rfeat);
            if(!c){
                CK(cudaMemcpyAsync(dest,src,feature_bytes,cudaMemcpyDeviceToHost,K.st));
                CK(cudaStreamSynchronize(K.st));
                continue;
            }
            for(size_t j=0;j<feature_bytes;j+=slice){
                const size_t n=std::min(slice,feature_bytes-j);
                CK(cudaMemcpyAsync(tmp.data(),src+j,n,cudaMemcpyDeviceToHost,K.st));
                CK(cudaStreamSynchronize(K.st));
                if(std::memcmp(dest+j,tmp.data(),n)){
                    std::fprintf(stderr,"BND unequal %d %d %zu\n",i,c,j);
                    return false;
                }
            }
        }
        std::fprintf(stderr,"BND equal %d %zu\n",i,feature_bytes*2);
        return true;
    }
    // Each verified owner has a separate probe and a lazy checkpoint.
    // Up to 2 x 800 MiB, and only under ample available RAM.
    struct Probe {int start=-1; std::vector<int> ids;} probes[2];
    int live_owner=0, permit=0;
    void discard(int k){
        auto& b=store[k];
        size_t blocks=b.data.blocks();
        pk.release(b.data);
        b=Boundary{};
        while(blocks && !pk.pool.free_.empty()){
            char* mem=pk.pool.free_.back();
            CK(cudaFreeHost(mem));
            pk.pool.free_.pop_back();
            pk.pool.total-=HostPool::BLK;--blocks;
        }
        probes[k]=Probe{};
    }
    void drop_all(){
        if(store[0].owner || store[1].owner)std::fprintf(stderr,"BND pressure drop\n");
        discard(0);discard(1);planned=0;permit=0;
    }
    bool reserve_optional(size_t count){
        auto& pool=pk.pool;
        size_t was=pool.free_.size();
        pool.free_.reserve(std::max(count,was));
        while(pool.free_.size()<count){
            char* mem=nullptr;
            auto err=cudaHostAlloc((void**)&mem,HostPool::BLK,cudaHostAllocPortable);
            if(err==cudaErrorMemoryAllocation){
                (void)cudaGetLastError();
                while(pool.free_.size()>was){
                    CK(cudaFreeHost(pool.free_.back()));pool.free_.pop_back();pool.total-=HostPool::BLK;
                }
                return false;
            }
            CK(err);
            pool.free_.push_back(mem);pool.total+=HostPool::BLK;
        }
        return true;
    }
    void select_owner(int id,int admission) override {
        if(mode!=4 && mode!=5)return;
        planned=0;
        if(pk.budget || !pk.parked.empty())throw std::runtime_error("isolated serving requires parking disabled");
        if(live_owner!=id || id<=0){
            if(dr)dr->rewound(0);
            for(auto& snap:snaps)pk.drop(snap);
            snaps.clear();toks.clear();wtok.clear();nprompt=0;hi=0;had_image=false;
            if(live_owner)std::fprintf(stderr,"BND owner change\n");
            live_owner=id;
        }
        permit=admission;
        if(mode!=4)return;
        int available=Parker::avail_mib();
        if(id<1||id>2||permit<=0||available<7168){drop_all();return;}
        if((permit==1||available<9216)&&store[0].owner&&store[1].owner){
            discard(2-id);
            std::fprintf(stderr,"BND trim to one\n");
        }
    }
    int resume_chunks(const int* ids,int n,int p,int owner) override {
        planned=0;
        const bool images=!E.imgs.empty();
        const bool prior_media=had_image;
        had_image=images;
        if(mode!=4 || owner!=live_owner || owner<1 || owner>2 || permit<=0 || !g_il||!dr||M.compact||pk.budget||pk.keep<1||!imgs_ok(ids,n)||
           images||prior_media||M.tmax!=1024||p>256||hi>2048||n-p<=4096||n-p>7168||
           (int)toks.size()!=p||short_read>=1024||Parker::avail_mib()<7168)return p;
        const double before=now_s();
        orig=p;full_len=n;skip_to=p+((n-p-1)/1024)*1024;
        const size_t need=compact_estimate(skip_to,p);
        if(need>compact_limit){std::fprintf(stderr,"BND skip budget %zu\n",need);return p;}
        std::fprintf(stderr,"BND projected %zu\n",need);
        Boundary start;
        initial_state(start,p);
        for(auto& b:store){
            if(b.owner!=owner||b.data.nprompt!=skip_to||b.start!=p||
               !std::equal(b.data.toks.begin(),b.data.toks.end(),ids))continue;
            if(p&&(start.origin[0]!=b.origin[0]||start.origin[1]!=b.origin[1]||start.origin[2]!=b.origin[2]))continue;
            const bool rebuild=b.total!=n;
            std::fprintf(stderr,"BND restore owner %d\n",b.owner);
            restore_frame(b,false);
            if(rebuild)replay(b,n);
            b.age=++tick;
            std::fprintf(stderr,"BND hit %d %d %d replay %d ms %.3f\n",p,skip_to,n,int(rebuild),(now_s()-before)*1e3);
            return skip_to;
        }
        // Record only a tiny token probe on the first miss. A second match
        // must have the same complete chunk IDs, origin and length.
        const int k=owner-1;
        auto& probe=probes[k].ids;
        auto& probe_start=probes[k].start;
        bool seen=probe_start==p && int(probe.size())==skip_to &&
            std::equal(probe.begin(),probe.end(),ids);
        if(!seen){probe.assign(ids,ids+skip_to);probe_start=p;}
        // A cold save may only fill the authenticated owner's unused slot.
        // Keep the original two-sighting rule for replacing any saved entry.
        const bool early=!seen && permit==2 && !store[k].owner &&
            Parker::avail_mib()>=(store[1-k].owner?10240:9216);
        if((!seen && !early) || permit!=2){
            std::fprintf(stderr,"BND defer %d %d\n",int(seen),permit);
            return p;
        }
        // Keep a more widely usable zero-origin checkpoint when the
        // current request already has a different short origin on that document.
        if(p>0 && store[k].start==0 &&
           common(store[k].data.toks,ids,n)>=4096)return p;
        const int available=Parker::avail_mib();
        // The second check prevents a pressure change from turning a first
        // observation into an eviction of the other user's checkpoint.
        if(available<8192 || (early && available<(store[1-k].owner?10240:9216)))return p;
        if(early)std::fprintf(stderr,"BND early owner %d available %d\n",owner,available);
        if(store[1-k].owner && !store[k].owner && available<10240)discard(1-k);
        auto& b=store[k];
        pk.release(b.data);
        b.data=Conv{};
        b.owner=owner;b.age=0;b.start=p;b.total=n;
        for(int c=0;c<3;++c){
            b.origin[c]=std::move(start.origin[c]);
            if(!c)try {b.feat[0].resize(feature_bytes*3);}
            catch(const std::bad_alloc&){discard(k);return p;}
        }
        planned=k+1;
        return p;
    }
    static bool imgs_ok(const int* ids,int n){
        for(int j=0;j<n;++j)if(ids[j]<0||ids[j]>=VOCAB)return false;
        return true;
    }
    void on_boundary(int pos,int t){
        if(!planned||t!=1024||pos+t>skip_to)return;
        auto& b=store[planned-1];
        int i=(pos-(skip_to-3072))/1024;
        if(i>=0 && Parker::avail_mib()<7168){drop_all();return;}
        if(i>=0&&i<3&&!compact_save(b,i)){
            planned=0;b=Boundary{};return;
        }
        if(pos+t!=skip_to)return;
        if(Parker::avail_mib()<7168){
            drop_all();std::fprintf(stderr,"BND low memory\n");return;
        }
        planned=0;
        if(hi!=skip_to||dr->inj_hi!=skip_to||dr->inj_lo!=full_len-D2RING+2*WMAX||
           dr->top!=skip_to||dr->pend||int(toks.size())!=skip_to) {
            std::fprintf(stderr,"BND reject state %d %d %d %d\n",hi,dr->inj_hi,dr->inj_lo,dr->top);
            return;
        }
        const double t0=now_s();
        const auto blocks=(compact_estimate(skip_to,0)-3*feature_bytes-slice-size_t(skip_to)*sizeof(int))/HostPool::BLK;
        if(!reserve_optional(blocks)){
            discard(b.owner-1);
            std::fprintf(stderr,"BND optional allocation skipped\n");
            return;
        }
        pk.take(b.data.snaps,skip_to,hi);
        pk.global_kv(b.data,skip_to,true);
        b.data.toks=toks;b.data.nprompt=skip_to;b.age=++tick;
        if(mode==1)restore_frame(b,true);
        size_t used=b.data.blocks()*HostPool::BLK+b.data.toks.capacity()*sizeof(int);
        for(int c=0;c<3;++c)used+=b.feat[c].capacity()+b.origin[c].capacity();
        std::fprintf(stderr,"BND extra %zu bytes pool %zu\n",used,pk.pool.total);
        if(used>compact_limit){discard(b.owner-1);std::fprintf(stderr,"BND skip size\n");return;}
        std::fprintf(stderr,"BND resident %d saved owner %d\n",int(store[0].age>0)+int(store[1].age>0),b.owner);
        std::fprintf(stderr,"BND %s %d %d %d ms %.3f\n",mode==1?"roundtrip":"saved",orig,skip_to,full_len,(now_s()-t0)*1000);
    }
