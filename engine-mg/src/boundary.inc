    // Private process-local text checkpoints. Normal rewind and its snapshot
    // eviction decisions have already run. Never short-circuit final chunks.
    static constexpr int slot_count=6;
    struct Boundary {
        bool park=false,published=false;
        Conv data;
        int start=0, total=0, owner=0;
        std::vector<unsigned char> origin[3], feat[3];
        long age=0;
        size_t charge=0;
    } store[slot_count];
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
    // Experimental. Keep only the two singleton KV banks of each global layer.
    // Compare every byte from the cross rank on save. Never assume equality.
    bool unique_global(Conv& v, int n, bool save) {
        if(M.compact || n<=0) return false;
        const size_t half=size_t(n)*HD*2;
        std::array<size_t,3> need{};
        const auto layers=M.cards[0].L.size();
        for(int c=0;c<3;++c)if(M.cards[c].L.size()!=layers)return false;
        for(size_t i=0;i<layers;++i){
            const int cross=int(i/4%3);
            for(int c=0;c<3;++c){
                const auto& l=M.cards[c].L[i];
                if(l.swa!=(i%4!=3))return false;
                if(l.swa)continue;
                if(l.nk!=(c==cross?2:1) || l.cap<n)return false;
                if(c!=cross)need[c]+=2*half;
            }
        }
        for(int c=0;c<3;++c){
            auto& banks=v.kv[c];
            const size_t nblk=(need[c]+HostPool::BLK-1)/HostPool::BLK;
            if(save){
                if(!banks.empty() || pk.pool.free_.size()<nblk)return false;
                banks.reserve(nblk);
                while(banks.size()<nblk)banks.push_back(pk.pool.get());
            }
            if(banks.size()!=nblk)return false;
        }
        all3([&](int c){
            CK(cudaSetDevice(c));
            auto& k=M.cards[c];
            Parker::Copier cp{pk.pool,v.kv[c],save,k.st};
            for(auto& l:k.L)if(!l.swa && l.nk==1){
                cp(l.K,half);cp(l.V,half);
            }
            CK(cudaStreamSynchronize(k.st));
        });
        std::vector<unsigned char> check;
        if(save)check.resize(slice);
        std::array<size_t,3> offset{};
        for(size_t i=3;i<layers;i+=4){
            const int cross=int(i/4%3);
            CK(cudaSetDevice(cross));
            auto& k=M.cards[cross];
            auto& l=k.L[i];
            for(int j=0;j<2;++j){
                const int src=(cross+1+j)%3;
                for(int kv=0;kv<2;++kv){
                    auto* ptr=reinterpret_cast<unsigned char*>((kv?l.V:l.K)+size_t(j)*l.cap*HD);
                    for(size_t idx=0;idx<half;){
                        const size_t at=offset[src], blk=at/HostPool::BLK, off=at%HostPool::BLK;
                        const size_t span=std::min(half-idx,HostPool::BLK-off);
                        const size_t count=save?std::min(span,slice):span;
                        auto* base=v.kv[src][blk]+off;
                        if(save){
                            CK(cudaMemcpyAsync(check.data(),ptr+idx,count,cudaMemcpyDeviceToHost,k.st));
                            CK(cudaStreamSynchronize(k.st));
                            if(memcmp(check.data(),base,count)){
                                std::fprintf(stderr,"P6 unequal KV %zu %d %d\n",i,j,kv);
                                return false;
                            }
                        }else CK(cudaMemcpyAsync(ptr+idx,base,count,cudaMemcpyHostToDevice,k.st));
                        idx+=count;offset[src]+=count;
                    }
                }
            }
            if(!save)CK(cudaStreamSynchronize(k.st));
        }
        if(save)std::fprintf(stderr,"P6 duplicate bytes verified %zu\n",offset[0]+offset[1]+offset[2]);
        return offset==need;
    }
    void restore_frame(Boundary& b,bool test){
        auto& data=b.data;
        auto& ss=data.snaps.at(0);
        if(test){pk.pool.mismatch.store(false);pk.pool.tested.store(0);pk.pool.roundtrip=true;}
        if(b.park) {
            if(!unique_global(data,data.nprompt,false))throw std::runtime_error("bad KV checkpoint");
        }else pk.global_kv(data,data.nprompt,false);
        pk.restore(ss);
        pk.pool.roundtrip=false;
        if(test){
            if(pk.pool.mismatch.load()||!pk.pool.tested.load())throw std::runtime_error("cache byte mismatch");
            std::fprintf(stderr,"BND checked %zu bytes\n",pk.pool.tested.load());
        }
        toks=data.toks;
        hi=ss.hi;
        if(ss.target_only){
            if(!b.park || hi!=data.nprompt || dr->inj_hi||dr->inj_lo||dr->pend||dr->top)
                throw std::runtime_error("park restore state");
            return;
        }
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
        if(end-D2RING+2*WMAX>=pos)return;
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

    // One default entry per authenticated owner. Never use the unscoped Parker list.
    int park_cap = env("MG_OWNER_MIB") ? std::atoi(env("MG_OWNER_MIB")) : 0;
    unsigned seen_owners=0;
    long park_writes=-1, park_swap=-1, park_stall=-1;
    int pending_slot=0;
    bool parking=false;
    bool enabled() const {
        switch(park_cap) {
            case 800: case 1024: case 1280: case 1536: case 2048: case 2560: case 3072: return true;
            default: return false;
        }
    }
    // Available memory and free pages are separate constraints. Keep room for
    // three ordinary 352 MiB snapshots and request allocations after parking.
    static constexpr int floor_mib=6144, allocation_floor=floor_mib+1152;
    size_t capacity_now() const {
        const long left=Parker::avail_mib();
        long free_kib=-1;
        if(auto* f=std::fopen("/proc/meminfo","r")){
            char line[160];
            while(std::fgets(line,sizeof line,f))std::sscanf(line,"MemFree: %ld",&free_kib);
            std::fclose(f);
        }
        if(left<=allocation_floor || free_kib<768*1024)return 0;
        return std::min(size_t(left-allocation_floor)*MiB,size_t(free_kib-768*1024)*1024);
    }
    static constexpr size_t MiB=size_t(1)<<20;
    static constexpr size_t slack_bytes=2*MiB; // vector headers, probes and bookkeeping
    size_t entry_cap() const {return parking ? size_t(park_cap)*MiB : compact_limit;}
    void finish_request(bool ok) override {
        if(!pending_slot)return;
        const int k=pending_slot-1;
        pending_slot=0;planned=0;
        if(!ok || !store[k].age || store[k].owner!=live_owner)discard(k);
        else store[k].published=true;
    }
    // The host process supplies the pressure decision; recheck the live reserve at allocation.
    bool headroom(size_t bytes) {
        int left=Parker::avail_mib();
        if(permit!=2 || left<allocation_floor+int((bytes+MiB-1)/MiB))return false;
        long swap=-1,free_kib=-1;
        if(auto* f=std::fopen("/proc/meminfo","r")){
            char line[160];
            while(std::fgets(line,sizeof line,f)){
                std::sscanf(line,"SwapFree: %ld",&swap);
                std::sscanf(line,"MemFree: %ld",&free_kib);
            }
            std::fclose(f);
        }
        // Reserve space for the ordinary prompt snapshot as well as active
        // requests. File cache reclaimability alone does not guarantee this.
        if(swap<1024*1024 || free_kib<0 || size_t(free_kib)<(bytes>>10)+768*1024){
            std::fprintf(stderr,"PARK free guard %ld swap %ld need %zu KiB\n",free_kib,swap,(bytes>>10)+768*1024);
            return false;
        }
        long writes=-1;
        if(auto* f=std::fopen("/proc/vmstat","r")){
            char line[160];
            while(std::fgets(line,sizeof line,f))if(std::sscanf(line,"pswpout %ld",&writes)==1)break;
            std::fclose(f);
        }
        long stall=-1;
        if(auto* f=std::fopen("/proc/pressure/memory","r")){
            char line[256];
            while(std::fgets(line,sizeof line,f)){
                if(std::strncmp(line,"full ",5))continue;
                const char* total=std::strstr(line,"total=");
                double avg=-1;
                if(!total || std::sscanf(total,"total=%ld",&stall)!=1 ||
                   std::sscanf(line,"full avg10=%lf",&avg)!=1 || !(avg>=0 && avg<=1.5))stall=-1;
                break;
            }
            std::fclose(f);
        }
        if(writes<0 || stall<0)return false;
        // All samples are cumulative from admission. No resetting the baseline
        // between copying the features, pinning memory and committing the slot.
        if(park_writes<0){park_writes=writes;park_swap=swap;park_stall=stall;}
        if(writes<park_writes || stall<park_stall || writes-park_writes>=256 ||
           swap+1024<park_swap || stall-park_stall>=50000){
            std::fprintf(stderr,"PARK skipped pressure pages %ld swap_free_delta_kib %ld stall_us %ld\n",
                         writes-park_writes,swap-park_swap,stall-park_stall);
            return false;
        }
        return true;
    }
    bool park_access(int owner,int pos,int n,const int* ids,int p){
        auto& b=store[owner-1];
        if(!b.park || !b.published || !b.age || b.owner!=owner || b.start!=p ||
           pos<=p || pos>=n || (pos-p)%1024 || pos-p<4096 ||
           int(b.data.toks.size())!=pos || b.data.snaps.size()!=1 ||
           b.feat[0].size()!=3*feature_bytes ||
           !std::equal(b.data.toks.begin(),b.data.toks.end(),ids))return false;
        const auto& snap=b.data.snaps.front();
        return snap.target_only && snap.pos==pos && snap.hi==pos;
    }
    size_t compact_estimate(int pos,int p) {
        size_t need=3*feature_bytes+slice+size_t(pos)*sizeof(int);
        auto rounded=[](size_t n){return ((n+HostPool::BLK-1)/HostPool::BLK)*HostPool::BLK;};
        for(int c=0;c<3;++c){
            size_t g=0,r=0;
            for(auto& l:M.cards[c].L){
                const size_t row=size_t(l.nk)*HD*4;
                if(l.swa)r+=row*std::min(pos,l.cap);
                else if(!parking || l.nk==1)g+=row*pos;
                need+=2*row*p;
            }
            if(!parking)r+=size_t(D2L)*std::min(D2RING,pos+WMAX)*dr->D[c].nk*HD*4;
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
    // Admission is per owner, 800 MiB by default with optional guarded long slots.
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
        if(k<2)probes[k]=Probe{};
    }
    void drop_all(){
        if(store[0].owner || store[1].owner)std::fprintf(stderr,"BND pressure drop\n");
        for(int k=0;k<slot_count;++k)discard(k);
        pending_slot=0;planned=0;permit=0;
    }
    bool reserve_optional(size_t count){
        auto& pool=pk.pool;
        size_t was=pool.free_.size();
        try {pool.free_.reserve(std::max(count,was));}
        catch(const std::bad_alloc&) {return false;}
        while(pool.free_.size()<count){
            if((parking || multi_prefix()) && !headroom((count-pool.free_.size())*HostPool::BLK)){
                while(pool.free_.size()>was){
                    CK(cudaFreeHost(pool.free_.back()));pool.free_.pop_back();pool.total-=HostPool::BLK;
                }
                return false;
            }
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
        if(pending_slot)finish_request(false);
        parking=false;park_writes=-1;
        if(id==1||id==2)seen_owners|=1u<<(id-1);
        planned=0;
        if(pk.budget || !pk.parked.empty())throw std::runtime_error("isolated serving requires parking disabled");
        if(live_owner!=id || id<=0){
            if(dr)dr->rewound(0);
            for(auto& snap:snaps)pk.drop(snap);
            snaps.clear();toks.clear();wtok.clear();nprompt=0;hi=0;had_image=false;
            if(live_owner)std::fprintf(stderr,"BND owner change\n");
            live_owner=id;
        }
        // 0 drop, 1 reduce residency, 2 admit, 3 retain without allocating.
        // Map 3 to read-only use internally. Never authorize a new allocation.
        const bool retain=(admission==3);
        permit=retain ? 1 : (admission>=0&&admission<=2?admission:0);
        if(mode!=4)return;
        int available=Parker::avail_mib();
        if(id<1||id>2||permit<=0||available<floor_mib){drop_all();return;}
        if(multi_prefix()){trim6(id,available,retain && available>=allocation_floor);return;}
        if(enabled() && available<floor_mib+128){
            for(int k=0;k<2;++k)if(store[k].park)discard(k);
        }
        const bool hold=retain && available>=allocation_floor;
        if(hold && store[0].published && store[1].published)
            std::fprintf(stderr,"P7 retain both, no new saves\n");
        if(((permit==1&&!hold)||available<floor_mib+128)&&store[0].owner&&store[1].owner){
            discard(2-id);
            std::fprintf(stderr,"BND trim to one\n");
        }
    }
    // Additional slots are interleaved by authenticated owner. Never dispatch on
    // an application label or trust a server hint to identify a cache hit.
    int prefix6_limit=0;
    void prefix6_hint(int n) override {prefix6_limit=n;}
    const int prefix6_chunks=optflow("MG_PREFIX6_CHUNKS");
    const bool prefix6=optflow("MG_PREFIX6")==1;
    bool multi_prefix() const {return prefix6 && mode==4 && enabled();}
    size_t charged6(int owner,int omit=-1) const {
        size_t sum=0;
        for(int k=owner-1;k<slot_count;k+=2)
            if(k!=omit)sum+=store[k].charge;
        return sum;
    }
    static size_t footprint6(const Boundary& b){
        size_t used=b.data.blocks()*HostPool::BLK+b.data.toks.capacity()*sizeof(int);
        for(int c=0;c<3;++c)used+=b.feat[c].capacity()+b.origin[c].capacity();
        return used;
    }
    // The original pressure gate still decides retention. On a shrink event
    // retain at most the most recent checkpoint of the current identity.
    void trim6(int owner,int available,bool hold){
        int keep=-1;
        for(int k=0;k<slot_count;++k){
            const auto& b=store[k];
            if(b.park && available<floor_mib+128)discard(k);
            else if(b.published && b.owner==owner && (keep<0||b.age>store[keep].age))
                keep=k;
        }
        if((permit==1 && !hold)||available<floor_mib+128){
            for(int k=0;k<slot_count;++k)
                if(k!=keep && store[k].owner)discard(k);
        }
    }
    bool shape6(const Boundary& b,int p,int n,int owner) const {
        const int pos=b.data.nprompt;
        if(!b.published || !b.age || b.owner!=owner || b.start!=p ||
           pos-p<4096 || (pos-p)%1024 || pos>=n ||
           int(b.data.toks.size())!=pos || b.data.snaps.size()!=1 ||
           b.feat[0].size()!=3*feature_bytes)return false;
        const auto& s=b.data.snaps.front();
        return s.target_only==b.park && s.pos==pos && s.hi==pos;
    }
    int resume6(const int* ids,int n,int p,int owner,double before){
        const int first=owner-1;
        Boundary start;
        bool captured=false;
        auto capture=[&](){
            if(!captured){initial_state(start,p);captured=true;}
        };
        int best=-1, empty=-1, oldest=-1, shared=0;
        for(int k=first;k<slot_count;k+=2){
            const auto& b=store[k];
            if(!b.owner){if(empty<0)empty=k;continue;}
            if(b.owner!=owner)throw std::runtime_error("misplaced checkpoint");
            if(oldest<0 || b.age<store[oldest].age)oldest=k;
            if(!b.published || b.start!=p)continue;
            const int same=common(b.data.toks,ids,n);
            // A near miss can guide the next *save* boundary only. Restoring
            // a truncated prefix out of a longer sliding ring is never valid.
            if(same<b.data.nprompt && same>=p+4096)shared=std::max(shared,same);
            if(!shape6(b,p,n,owner) || same!=b.data.nprompt ||
               (best>=0 && store[best].data.nprompt>=b.data.nprompt))continue;
            capture();
            if(p && (start.origin[0]!=b.origin[0] || start.origin[1]!=b.origin[1] ||
                     start.origin[2]!=b.origin[2]))continue;
            best=k;
        }
        if(best>=0){
            auto& b=store[best];
            restore_frame(b,false);
            if(b.park || b.total!=n)replay(b,n);
            b.age=++tick;
            std::fprintf(stderr,"P8 hit owner %d slot %d origin %d restored %d total %d ms %.3f\n",
                         owner,best,p,b.data.nprompt,n,(now_s()-before)*1000);
            return b.data.nprompt;
        }
        if(permit!=2 || n-p>131072)return p;
        parking=n-p>7168;
        const int limit=prefix6_chunks>=4 && prefix6_chunks<=100?prefix6_chunks:100;
        skip_to=std::min(p+limit*1024,p+((n-p-(parking && prefix6_limit<p+4096?64:1))/1024)*1024);
        if(prefix6_limit>=p+4096 && prefix6_limit<skip_to)
            skip_to=p+((prefix6_limit-p)/1024)*1024;
        if(shared>=p+4096 && shared<skip_to)
            skip_to=p+((shared-p)/1024)*1024;
        if(skip_to<p+4096)return p;
        // Target-only saves handle chunks preceding the draft horizon.
        if(n-D2RING+2*WMAX>=skip_to)parking=true;
        const int available=Parker::avail_mib();
        if(available<(parking?allocation_floor:8192))return p;
        const size_t ceiling=size_t(park_cap)*MiB;
        const size_t host=capacity_now();
        const int requested=skip_to;
        auto plan=[&](int omit){
            const size_t charged=charged6(owner,omit);
            if(charged>=ceiling)return p;
            const size_t budget=std::min(std::min(ceiling-charged,entry_cap()),host);
            int pos=requested;
            while(pos>=p+4096 && compact_estimate(pos,p)+slack_bytes>budget)pos-=1024;
            return pos;
        };
        int k=empty;
        skip_to=k<0?p:plan(k);
        // Replacement needs the same full token probe twice. Never evict the
        // other owner to fill a new slot, even when MemAvailable looks ample.
        auto& probe=probes[first];
        const bool seen=probe.start==p && int(probe.ids.size())==requested &&
                        std::equal(probe.ids.begin(),probe.ids.end(),ids);
        if(!seen){probe.ids.assign(ids,ids+requested);probe.start=p;}
        if(skip_to<p+4096){
            if(idle7 || !seen || oldest<0)return p;
            k=oldest;
            skip_to=plan(k);
            if(skip_to<p+4096)return p;
        }
        if(n-D2RING+2*WMAX>=skip_to)parking=true;
        if(!parking && !seen && available<(charged6(3-owner)?10240:9216))return p;
        const size_t charge=compact_estimate(skip_to,p)+slack_bytes;
        if(!headroom(charge))return p;
        capture();
        if(!headroom(charge))return p;
        if(store[k].owner)discard(k);
        auto& b=store[k];
        b.park=parking;b.owner=owner;b.start=p;b.total=n;b.charge=charge;
        for(int c=0;c<3;++c)b.origin[c]=std::move(start.origin[c]);
        try{b.feat[0].resize(3*feature_bytes);}
        catch(const std::bad_alloc&){discard(k);return p;}
        pending_slot=planned=k+1;
        std::fprintf(stderr,"P8 plan owner %d slot %d origin %d pos %d charge %zu combined %zu\n",
                     owner,k,p,skip_to,charge,charged6(owner));
        return p;
    }
    int resume_chunks(const int* ids,int n,int p,int owner) override {
        planned=0;
        const bool images=!E.imgs.empty();
        const bool prior_media=had_image;
        had_image=images;
        if(mode!=4 || owner!=live_owner || owner<1 || owner>2 || permit<=0 || !g_il||!dr||M.compact||pk.budget||pk.keep<1||!imgs_ok(ids,n)||
           images||prior_media||M.tmax!=1024||p>256||hi>2048||n-p<=4096||
           (int)toks.size()!=p||short_read>=1024||Parker::avail_mib()<floor_mib)return p;
        const double before=now_s();
        orig=p;full_len=n;skip_to=p+((n-p-1)/1024)*1024;
        if(multi_prefix())return resume6(ids,n,p,owner,before);
        const int slot=owner-1;
        auto& prev=store[slot];
        const bool multi=enabled() && seen_owners==3;
        if(multi && park_access(owner,prev.data.nprompt,n,ids,p)){
            Boundary origin;
            initial_state(origin,p);
            if(!p||(origin.origin[0]==prev.origin[0]&&origin.origin[1]==prev.origin[1]&&origin.origin[2]==prev.origin[2])){
                restore_frame(prev,false);
                replay(prev,n);
                prev.age=++tick;
                std::fprintf(stderr,"PARK hit owner %d origin %d restored %d total %d ms %.3f\n",owner,p,prev.data.nprompt,n,(now_s()-before)*1000);
                return prev.data.nprompt;
            }
        }
        // RC1 prefixes may cross a chunk boundary on a new turn. Preserve their
        // original chunk schedule and recompute draft injection against the new end.
        if(multi && !prev.park && prev.published && prev.owner==owner && prev.age &&
           prev.start==p && prev.data.nprompt<skip_to && prev.data.nprompt>=p+4096 &&
           int(prev.data.toks.size())==prev.data.nprompt && prev.data.snaps.size()==1 &&
           std::equal(prev.data.toks.begin(),prev.data.toks.end(),ids)){
            Boundary origin;
            initial_state(origin,p);
            if(!p||(origin.origin[0]==prev.origin[0]&&origin.origin[1]==prev.origin[1]&&origin.origin[2]==prev.origin[2])){
                restore_frame(prev,false);
                replay(prev,n);
                prev.age=++tick;
                std::fprintf(stderr,"PARK extended owner %d origin %d restored %d total %d\n",owner,p,prev.data.nprompt,n);
                return prev.data.nprompt;
            }
        }
        if(n-p>7168){
            if(!multi || permit!=2 || (prev.owner && !prev.park) || n-p>131072)return p;
            parking=true;
            // Save complete target chunks. A far-away suffix needs no preceding
            // draft rows. Three checked feature blocks suffice for a shorter return.
            // Keep template delimiters out of the parked prefix when possible.
            skip_to=std::min(p+((n-p-64)/1024)*1024,p+100*1024);
            const size_t budget=std::min(entry_cap(),capacity_now());
            while(skip_to>=p+4096 && compact_estimate(skip_to,p)+slack_bytes>budget)skip_to-=1024;
            std::fprintf(stderr,"P6 owner %d requested_mib %d budget_mib %zu planned %d avail_mib %d\n",owner,park_cap,budget/MiB,skip_to,Parker::avail_mib());
            if(skip_to<p+4096 || !headroom(compact_estimate(skip_to,p)+slack_bytes))return p;
        }
        const size_t need=compact_estimate(skip_to,p);
        if(need>entry_cap()){std::fprintf(stderr,"BND skip budget %zu\n",need);return p;}
        std::fprintf(stderr,"BND projected %zu\n",need);
        Boundary start;
        initial_state(start,p);
        for(auto& b:store){
            if(b.park||!b.published||!b.age||b.data.snaps.size()!=1||int(b.data.toks.size())!=skip_to||
               b.owner!=owner||b.data.nprompt!=skip_to||b.start!=p||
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
            Parker::avail_mib()>=(parking ? allocation_floor : (store[1-k].owner?10240:9216));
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
        if(available<(parking ? allocation_floor : 8192) || (early && available<(parking ? allocation_floor : (store[1-k].owner?10240:9216))))return p;
        if(early)std::fprintf(stderr,"BND early owner %d available %d\n",owner,available);
        if(!parking && store[1-k].owner && !store[k].owner && available<10240)discard(1-k);
        auto& b=store[k];
        if(enabled() && b.owner)discard(k);
        else pk.release(b.data);
        b.data=Conv{};
        b.park=parking;b.published=false;
        pending_slot=k+1;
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
        const int k=planned-1;
        auto& b=store[k];
        int i=(pos-(skip_to-3072))/1024;
        if(i>=0 && Parker::avail_mib()<floor_mib){drop_all();return;}
        if(i>=0&&i<3&&!compact_save(b,i)){
            planned=0;b=Boundary{};return;
        }
        if(pos+t!=skip_to)return;
        if(Parker::avail_mib()<floor_mib){
            drop_all();std::fprintf(stderr,"BND low memory\n");return;
        }
        planned=0;
        const bool no_rows=parking && full_len-D2RING+2*WMAX>=skip_to;
        if(hi!=skip_to||(!no_rows&&(dr->inj_hi!=skip_to||dr->inj_lo!=full_len-D2RING+2*WMAX||
           dr->top!=skip_to))||dr->pend||int(toks.size())!=skip_to) {
            std::fprintf(stderr,"BND reject state %d %d %d %d\n",hi,dr->inj_hi,dr->inj_lo,dr->top);
            return;
        }
        const double t0=now_s();
        const auto blocks=(compact_estimate(skip_to,0)-3*feature_bytes-slice-size_t(skip_to)*sizeof(int))/HostPool::BLK;
        if(((parking || multi_prefix()) && !headroom(blocks*HostPool::BLK))||!reserve_optional(blocks)){
            discard(k);
            std::fprintf(stderr,"BND optional allocation skipped\n");
            return;
        }
        pk.take(b.data.snaps,skip_to,hi,parking);
        if(parking){
            try {
                if(!unique_global(b.data,skip_to,true)){discard(k);return;}
            } catch(const std::bad_alloc&){discard(k);return;}
        }else pk.global_kv(b.data,skip_to,true);
        b.data.toks=toks;b.data.nprompt=skip_to;b.age=++tick;
        if(mode==1)restore_frame(b,true);
        const size_t used=footprint6(b);
        if(multi_prefix() && (used+slice+slack_bytes>b.charge || charged6(b.owner)>size_t(park_cap)*MiB || !headroom(0))){
            discard(k);return;
        }
        std::fprintf(stderr,"BND extra %zu bytes pool %zu\n",used,pk.pool.total);
        if(parking)std::fprintf(stderr,"PARK staged owner %d pos %d cost %zu\n",b.owner,skip_to,used);
        if(used>entry_cap() || (parking && (used+slice+slack_bytes>entry_cap() || !headroom(0)))){discard(k);std::fprintf(stderr,"BND skip size\n");return;}
        std::fprintf(stderr,"BND resident %d saved owner %d\n",int(std::count_if(store,store+slot_count,[](const Boundary& x){return x.age>0;})),b.owner);
        std::fprintf(stderr,"BND %s %d %d %d ms %.3f\n",mode==1?"roundtrip":"saved",orig,skip_to,full_len,(now_s()-t0)*1000);
    }
